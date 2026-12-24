# SPDX-License-Identifier: Apache-2.0
"""Try proposed prompt changes on scratch copies. Nothing here writes to a live prompt."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable, Sequence

from halolive.eval.dojo import safety
from halolive.eval.dojo.coach import apply_diff
from halolive.eval.dojo.config import REPO, PromptSet


def _key(r: dict[str, Any]) -> tuple[Any, ...]:
    return (r["scenario"], r["tested"], r["user"], r["seed"])


@dataclass
class Evaluation:
    records: list[dict[str, Any]]
    tune_by_seed: list[float]
    held_by_seed: list[float]

    @classmethod
    def from_records(cls, records: list[dict[str, Any]], *, seeds: Sequence[int]) -> "Evaluation":
        def by_seed(held: bool) -> list[float]:
            groups = [[r["result"]["mean"] for r in records if r["seed"] == s and r["held_out"] is held and r["result"]["ok"]]
                      for s in seeds]
            return [mean(g) for g in groups if g]

        return cls(records, by_seed(False), by_seed(True))

    def failed(self) -> int:
        return sum(not r["result"]["ok"] for r in self.records)


def better(base: Evaluation, cand: Evaluation) -> tuple[bool, str, dict[str, float]]:
    """Paired comparison on the same scenarios, roles and seeds."""
    spread = max(base.tune_by_seed) - min(base.tune_by_seed)
    before = {_key(r): r for r in base.records}
    deltas = [r["result"]["mean"] - before[_key(r)]["result"]["mean"] for r in cand.records
              if not r["held_out"] and r["result"]["ok"] and before.get(_key(r), {"result": {"ok": False}})["result"]["ok"]]
    gain = mean(deltas) if deltas else mean(cand.tune_by_seed) - mean(base.tune_by_seed)
    error = 2 * stdev(deltas) / math.sqrt(len(deltas)) if len(deltas) > 1 else 0.0
    held = mean(cand.held_by_seed) - mean(base.held_by_seed) if cand.held_by_seed and base.held_by_seed else 0.0
    nums = {"gain": round(gain, 3), "needed": round(max(spread, error), 3), "held_out_change": round(held, 3)}
    if cand.failed() > base.failed():
        return False, "more conversations could not be scored than before", nums
    if gain <= max(spread, error):
        return False, "gain is within normal variation", nums
    if held < 0:
        return False, "held-out scenarios got worse", nums
    return True, "scores improved beyond normal variation", nums


def compare_bench(base: list[dict[str, Any]], cand: list[dict[str, Any]]) -> tuple[bool, str]:
    b, c = (mean(r["auto_total"] for r in reps) for reps in (base, cand))

    def passes(reps: list[dict[str, Any]], row: Any) -> list[bool]:
        return [x["score"] == x["max"] for r in reps for x in r["core_rows"] if x["id"] == row]

    lost = [x["id"] for x in base[0]["core_rows"] if all(passes(base, x["id"])) and not any(passes(cand, x["id"]))]
    note = f"benchmark {b:g} before, {c:g} after" + (f"; rows newly failing every time: {lost}" if lost else "")
    return c >= b and not lost, note


@dataclass
class Outcome:
    prompts: PromptSet
    evaluation: Evaluation
    decisions: list[dict[str, Any]] = field(default_factory=list)


def try_diffs(
    prompts: PromptSet,
    base: Evaluation,
    diffs: list[dict[str, Any]],
    *,
    evaluate: Callable[[PromptSet], Evaluation],
    bench_gate: Callable[[PromptSet], tuple[bool, str]],
) -> Outcome:
    out = Outcome(prompts, base)
    for d in diffs:
        trial = apply_diff(out.prompts, d)
        result = evaluate(trial)
        ok, why, nums = better(out.evaluation, result)
        bench = "not run: the scores already ruled it out"
        if ok:
            ok, bench = bench_gate(trial)
            why = why if ok else "benchmark regressed"
        out.decisions.append({**d, "kept": ok, "why": why, "benchmark": bench, **nums})
        if ok:
            out.prompts, out.evaluation = trial, result
    return out


def run_bench(prompts: PromptSet, avatar: str, out_dir: Path, *, times: int = 2) -> list[dict[str, Any]]:
    """bench62_v5 with these prompts added, in a process that inherits the scratch memory paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = out_dir / "prompt.txt"
    suffix.write_text(prompts.bench_suffix(avatar), encoding="utf-8")
    reports = []
    for i in range(times):
        dest = out_dir / f"run{i + 1}"
        safety.wait_until_cool()
        subprocess.run(
            [sys.executable, "-m", "halolive.eval.benchmark_62_v5", "--mode", "auto", "--out", str(dest),
             "--system-suffix-file", str(suffix)],
            cwd=REPO, env=dict(os.environ), check=True, timeout=600, stdout=subprocess.DEVNULL,
        )
        reports.append(json.loads((dest / "bench62_v5.json").read_text(encoding="utf-8")))
    return reports
