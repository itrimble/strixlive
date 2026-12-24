# SPDX-License-Identifier: Apache-2.0
"""``python -m halolive.eval.dojo --scenarios 20 --text-only --seed 7 [--improve]``"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import threading
from datetime import date
from pathlib import Path
from typing import Any, Callable

from halolive.eval.dojo import coach, config, improve, loop, report, safety

LIMITS = [
    "Text only: Smart Turn, voice detection, first-audio time and silences inside a reply need the voice sample.",
    "Replies are read after the live cleaner has removed bold, bullets and backticks, which is what a listener would get.",
    "The avatar gets 4 read-only tools with canned results. Live offers about 80, so tool choice is not tested.",
    "The private user profile and saved memories are left out on purpose.",
]


def _similarity() -> Callable[[str, str], float]:
    from halolive.mind.embeddings import cosine_sim, get_embedder

    emb, cache, lock = get_embedder(), {}, threading.Lock()

    def vec(text: str) -> Any:
        with lock:
            if text not in cache:
                cache[text] = emb.encode_document(text)
                if cache[text] is None:
                    raise RuntimeError("the topic-drift check needs the local embedding model, which did not load")
            return cache[text]

    return lambda a, b: cosine_sim(vec(a), vec(b))


def _args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m halolive.eval.dojo")
    ap.add_argument("--scenarios", type=int, default=20)
    ap.add_argument("--text-only", action="store_true", help="the default: no voice, no video")
    ap.add_argument("--voice-sample", type=int, default=0, metavar="N", help="speak N finished conversations from --out")
    ap.add_argument("--allow-live-switch", action="store_true", help="required by --voice-sample: it switches the live avatar")
    ap.add_argument("--seed", type=int, default=7, help="this seed and the next one are both run")
    ap.add_argument("--avatars", default="amanda,velvet")
    ap.add_argument("--mood", action="append", default=[], metavar="NAME=MOOD")
    ap.add_argument("--brain-mode", choices=("hangout", "cascade"), default="hangout")
    ap.add_argument("--improve", action="store_true", help="propose up to 3 prompt changes and test them on scratch copies")
    ap.add_argument("--resume", action="store_true", help="reuse conversations already in --out for unchanged prompts")
    ap.add_argument("--workers", type=int, default=1, help="conversations at once")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    args.avatars = tuple(n.strip() for n in args.avatars.split(","))
    if len(args.avatars) != 2:
        ap.error("--avatars needs exactly two names")
    if args.voice_sample and (args.text_only or not args.allow_live_switch):
        ap.error("--voice-sample needs --allow-live-switch and cannot be combined with --text-only")
    return args


def main(
    argv: list[str] | None = None,
    *,
    llm: Any = None,
    gateway_health: Callable[[], dict[str, Any]] = safety.gateway_health,
    similarity: Callable[[str, str], float] | None = None,
    prompts: config.PromptSet | None = None,
) -> int:
    args = _args(argv)
    out = Path(args.out) if args.out else config.REPO / "runs" / "dojo" / date.today().isoformat()
    out.mkdir(parents=True, exist_ok=True)
    try:
        with safety.isolated(out / "scratch"), safety.gpu_lock(safety.default_lock_path()):
            if args.voice_sample:
                return _voice(args, out, gateway_health)
            return _run(args, out, llm, gateway_health, similarity, prompts)
    except safety.NotSafe as exc:
        print(f"[dojo] stopped: {exc}", file=sys.stderr)
        return 3


def _voice(args: argparse.Namespace, out: Path, health: Any) -> int:
    from halolive.eval.dojo import voice

    rows = [json.loads(x) for x in (out / "transcripts.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["pass"] == "before" and r["seed"] == args.seed]
    # Spread the sample over the scenario list and alternate the avatars.
    names = list(dict.fromkeys(r["scenario"] for r in rows))
    picks = [names[i * len(names) // args.voice_sample] for i in range(min(args.voice_sample, len(names)))]
    sample = [next(r for r in rows if r["scenario"] == s and r["tested"] == args.avatars[i % 2]) for i, s in enumerate(picks)]
    result = voice.run_sample(sample, out / "audio", engine=voice.Engine(), health=health)
    (out / "voice.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("first_audio", "gaps", "smart_turn", "restored")}, indent=2))
    return 0


def _run(args: argparse.Namespace, out: Path, llm: Any, health: Any, similarity: Any, prompts: Any) -> int:
    from halolive.eval.benchmark_50_v3 import _resolved_mind_endpoint
    from halolive.eval.dojo.llm import LocalLLM

    safety.assert_no_live_call(health)
    llm = llm or LocalLLM(safety.RecordedTools())
    similarity = similarity or _similarity()
    scenarios = {s.id: s for s in config.load_scenarios()[: args.scenarios]}
    moods = dict(m.split("=", 1) for m in args.mood)
    prompts = prompts or config.load_prompts(args.avatars, brain_mode=args.brain_mode, moods=moods)
    seeds = [args.seed, args.seed + 1]
    jobs = loop.plan(list(scenarios.values()), args.avatars, seeds=seeds)
    done: dict[Any, dict[str, Any]] = {}
    log = out / "transcripts.jsonl"
    if args.resume and log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            job = loop.Job(r["scenario"], r["tested"], r["user"], r["seed"])
            done[(r["prompt"], job)] = {**vars(job), "held_out": r["held_out"], "result": r["result"]}
    else:
        log.write_text("", encoding="utf-8")
    write_lock = threading.Lock()

    def evaluate(trial: config.PromptSet, label: str) -> improve.Evaluation:
        # An avatar whose prompt the change does not touch keeps its earlier result instead of being rerun.
        system = {a: hashlib.sha256(config.avatar_system_prompt(trial, a).encode()).hexdigest()[:12] for a in args.avatars}

        def one(job: loop.Job) -> dict[str, Any]:
            key = (system[job.tested], job)
            if key in done:
                return done[key]
            safety.wait_until_cool()
            safety.assert_no_live_call(health)
            sc = scenarios[job.scenario]
            conv = loop.run_conversation(sc, tested=job.tested, user=job.user, prompts=trial, user_prompts=prompts,
                                         llm=llm, seed=job.seed, similarity=similarity)
            result = coach.score(conv, sc, llm, seed=job.seed, persona=prompts.personas[job.tested])
            row = {"pass": label, "held_out": sc.held_out, "prompt": key[0]}
            with write_lock:
                done[key] = {**vars(job), "held_out": sc.held_out, "result": result}
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({**row, **conv.as_dict(), "result": result}) + "\n")
                print(f"[dojo] {label} {job.scenario} {job.tested} {conv.stop_reason} {result['mean']} {conv.wall_s}s", flush=True)
            return done[key]

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers))
        try:
            records = list(pool.map(one, jobs))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return improve.Evaluation.from_records(records, seeds=seeds)

    base = evaluate(prompts, "before")
    outcome = improve.Outcome(prompts, base)
    meta = {"date": date.today().isoformat(), "scenarios": len(scenarios), "seeds": seeds, "avatars": args.avatars,
            "brain_mode": args.brain_mode, "model": _resolved_mind_endpoint()[1], "limits": LIMITS}
    if (out / "voice.json").exists():
        meta["voice"] = json.loads((out / "voice.json").read_text(encoding="utf-8"))

    def write(final: improve.Evaluation | None, decisions: list[dict[str, Any]]) -> None:
        scores = {**meta, "temperature": prompts.temperature, "baseline": report.summary(base),
                  "final": report.summary(final) if final else None, "decisions": decisions,
                  "conversations": [{k: v for k, v in r.items()} for r in base.records]}
        (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
        (out / "report.md").write_text(report.markdown(base, final, decisions, meta), encoding="utf-8")

    write(None, [])
    if args.improve:
        tuning = {s.id for s in scenarios.values() if not s.held_out}
        diffs = coach.propose(base.records, prompts, llm, seed=args.seed, allowed_ids=tuning)
        (out / "proposals.json").write_text(json.dumps(diffs, indent=2) + "\n", encoding="utf-8")
        bench: dict[str, Any] = {}
        trials = iter(range(1, len(diffs) + 1))

        def gate(trial: config.PromptSet) -> tuple[bool, str]:
            safety.assert_no_live_call(health)
            avatar = args.avatars[0]
            if "base" not in bench:
                bench["base"] = improve.run_bench(prompts, avatar, out / "bench" / "before")
            cand = improve.run_bench(trial, avatar, out / "bench" / f"trial{next(trials)}")
            return improve.compare_bench(bench["base"], cand)

        passes = iter(f"trial{i}" for i in range(1, len(diffs) + 1))
        outcome = improve.try_diffs(prompts, base, diffs, evaluate=lambda p: evaluate(p, next(passes)), bench_gate=gate)
        write(outcome.evaluation, outcome.decisions)
    print(json.dumps({"out": str(out), **report.summary(base), "kept": sum(d["kept"] for d in outcome.decisions)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
