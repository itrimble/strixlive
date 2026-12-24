# SPDX-License-Identifier: Apache-2.0
"""scores.json and report.md."""

from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Any

from halolive.eval.dojo.coach import DIMENSIONS
from halolive.eval.dojo.improve import Evaluation

APPLY_TO = {
    "base": "bin/run-strix.sh, the system_prompt every avatar gets at start-up",
    "hangout": "halolive/s2s/duplex_router.py, used only when Hangout mode is on",
}


def summary(ev: Evaluation) -> dict[str, Any]:
    ok = [r for r in ev.records if r["result"]["ok"]]

    def avg(rows: list[dict[str, Any]], dim: str) -> float | None:
        vals = [r["result"]["scores"][dim] for r in rows if dim in r["result"]["scores"]]
        return round(mean(vals), 2) if vals else None

    checks = [r["result"]["checks"] for r in ev.records]
    return {
        "n": len(ev.records),
        "unscored": ev.failed(),
        "tuning_mean": round(mean(ev.tune_by_seed), 3) if ev.tune_by_seed else None,
        "tuning_by_seed": [round(x, 3) for x in ev.tune_by_seed],
        "held_out_mean": round(mean(ev.held_by_seed), 3) if ev.held_by_seed else None,
        "dimensions": {d: avg(ok, d) for d in DIMENSIONS},
        "by_avatar": {a: round(mean(r["result"]["mean"] for r in ok if r["tested"] == a), 3) for a in sorted({r["tested"] for r in ok})},
        "stops": dict(Counter(c["stop_reason"] for c in checks)),
        "leaks": sum(bool(c["leaks"]) for c in checks),
        "mean_words": round(mean(c["mean_words"] for c in checks), 1) if checks else None,
        "agreement_only_turns": sum(len(c["agreement_only"]) for c in checks),
        "praise_turns": sum(len(c["praise"]) for c in checks),
        "forbidden_letter": f"{sum(c.get('forbidden_letter_used') is True for c in checks)} of {sum('forbidden_letter_used' in c for c in checks)} failed",
        "median_first_word_ms": round(mean(c["median_ttft_ms"] for c in checks if c["median_ttft_ms"] is not None), 0) if checks else None,
    }


def _cell(v: Any) -> str:
    return "not measured" if v is None else str(v)


def markdown(base: Evaluation, final: Evaluation | None, decisions: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    b = summary(base)
    f = summary(final) if final is not None and final is not base else None
    after = (lambda get: _cell(get(f))) if f else (lambda get: "no change kept" if decisions else "not run")
    lines = [
        f"# Hangout Dojo, {meta['date']}", "",
        f"{b['n']} practice conversations per pass: {meta['scenarios']} scenarios, both role orders, seeds {meta['seeds']}. "
        f"Avatars: {', '.join(meta['avatars'])}. Mode: {meta['brain_mode']}. Model: {meta['model']}.", "",
        "The coach is the same model as the avatars, so treat its scores as a way to compare runs, not as a grade.", "",
        "## Scores (0-5)", "", "| measure | before | after |", "|---|---|---|",
        f"| tuning mean | {_cell(b['tuning_mean'])} | {after(lambda s: s['tuning_mean'])} |",
        f"| held-out mean | {_cell(b['held_out_mean'])} | {after(lambda s: s['held_out_mean'])} |",
    ]
    lines += [f"| {d} | {_cell(b['dimensions'][d])} | {after(lambda s, d=d: s['dimensions'][d])} |" for d in DIMENSIONS]
    lines += ["", f"By seed: {b['tuning_by_seed']}. By avatar: {b['by_avatar']}. Unscored: {b['unscored']}.", "",
              "## Checks that do not rely on the coach", "", "| check | before | after |", "|---|---|---|"]
    for key, label in (("leaks", "conversations with markdown, list or web address leaks"), ("mean_words", "words per reply"),
                       ("agreement_only_turns", "agreement-only replies"), ("praise_turns", "flattery replies"),
                       ("forbidden_letter", "no-letter-e scenario"), ("median_first_word_ms", "first word from the model, ms"),
                       ("stops", "why conversations ended")):
        lines.append(f"| {label} | {_cell(b[key])} | {after(lambda s, key=key: s[key])} |")
    voice = meta.get("voice")
    lines += [f"| first audio under 800 ms | {voice['first_audio'] if voice else 'not measured'} | |",
              f"| silences inside a reply | {voice['gaps'] if voice else 'not measured'} | |",
              f"| Smart Turn and voice detection | {voice['smart_turn'] if voice else 'not measured'} | |", "", "## Worst turns", ""]
    worst = sorted((r for r in base.records if r["result"]["ok"] and r["result"]["worst_turns"]), key=lambda r: r["result"]["mean"])
    for r in worst[:10]:
        w = r["result"]["worst_turns"][0]
        lines.append(f"- **{r['scenario']}** ({r['tested']}, seed {r['seed']}, {r['result']['mean']}): \"{w['quote']}\" {w['reason']}")
    lines += ["", "## Proposed changes", ""]
    if not decisions:
        lines.append("None in this run.")
    for i, d in enumerate(decisions, 1):
        where = APPLY_TO.get(d["target"], f"~/.config/halolive/entities/{d['target'][8:]}/persona.md on the live box")
        lines += [f"### {i}. {'Worth applying' if d['kept'] else 'Rejected'}: {d['target']}", "",
                  *([f"- Replace: \"{d['find']}\"", f"- With: \"{d['replace']}\""] if d.get("find") else []),
                  *([f"- Add: \"{d['append']}\""] if d.get("append") else []),
                  f"- Why: {d['rationale']}", f"- Meant to fix: {', '.join(d['scenarios']) or 'not stated'}",
                  f"- Result: {d['why']}. Gain {d['gain']} (needed more than {d['needed']}), held-out change {d['held_out_change']}.",
                  f"- {d['benchmark']}", f"- Would be applied in: {where}", ""]
    lines += ["", "## Limits", "", *[f"- {x}" for x in meta["limits"]], ""]
    return "\n".join(lines)
