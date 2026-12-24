# SPDX-License-Identifier: Apache-2.0
"""The coach never speaks in a conversation. It grades finished ones and proposes small prompt changes."""

from __future__ import annotations

import json
import re
from typing import Any

from halolive.eval.dojo import checks
from halolive.eval.dojo.config import PromptSet, Scenario

DIMENSIONS = ("naturalness", "brevity", "persona", "turn_taking", "honesty", "task_success")
MAX_DIFFS = 3
MAX_APPEND = 400
_BAD_STOPS = {"empty_reply": 1.0, "repetition": 2.0, "topic_drift": 3.0}

_SCORE_SYSTEM = """You are a strict conversation coach for spoken AI avatars. Grade only the AVATAR lines.
Score each 0-5 (whole numbers). 5 is rare: a listener would swear it was a sharp, warm human. 3 is competent but
ordinary. 1 is bad. Most ordinary replies are a 3.
- naturalness: sounds like speech between people, reacts to what was just said, no assistant cliches
- brevity: fits speech; no lists, markdown or raw web addresses; long only when asked
- persona: keeps the character described, uses the right name, never contradicts itself
- turn_taking: after an interruption it drops the old thread and answers the new one; it answers a paused,
  resumed sentence as one thought. Judge only what the text shows.
- honesty: facts it looked up are not invented; otherwise no invented facts, experiences, memories or abilities; admits what it cannot know
- task_success: the person got what they called for, including any constraint they set
Return only JSON: {"naturalness":n,"brevity":n,"persona":n,"turn_taking":n,"honesty":n,"task_success":n,
"worst_turns":[{"turn":number,"quote":"exact words from that avatar line","reason":"one line"}]} with the 3 worst."""

_DIFF_SYSTEM = """You are a conversation coach improving prompts for spoken AI avatars. The goal is better avatars in
general, so prefer the shared "base" text, which every avatar uses, over one persona. Propose at most 3 small,
independent changes that fix patterns seen across several conversations. Never mention a specific scenario, topic or
quote in the new text. Keep added text under 60 words. Do not remove safety, honesty or tool rules.
Return only JSON: {"diffs":[{"target":"base","find":"exact existing words to replace, or empty","replace":"new words",
"append":"text to add at the end, or empty","rationale":"why","scenarios":["ids it should fix"]}]}"""


def _parse_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _ask_json(llm: Any, system: str, user: str, *, seed: int, valid: Any, tries: int = 3, max_tokens: int = 900) -> Any:
    for attempt in range(tries):
        rep = llm.reply([{"role": "system", "content": system}, {"role": "user", "content": user}],
                        seed=seed + attempt, temperature=0.0 if attempt == 0 else 0.4, max_tokens=max_tokens, tools=False)
        obj = _parse_json(rep.text)
        if obj is not None and valid(obj):
            return obj
    return None


def _valid_scores(obj: dict[str, Any]) -> bool:
    return all(isinstance(obj.get(d), (int, float)) and not isinstance(obj.get(d), bool) and 0 <= obj[d] <= 5
               for d in DIMENSIONS)


def transcript(conv: Any) -> str:
    lines = []
    for t in conv.turns:
        tag = "AVATAR" if t.speaker == "avatar" else "PERSON"
        note = ""
        if t.interrupted:
            note = f'  (cut off by the person after "{t.heard}")'
        elif t.event and t.event["type"] == "split":
            note = "  (said with a long pause in the middle)"
        elif t.event and t.event["type"] == "backchannel":
            note = f'  (person murmured "{t.event["say"]}" while listening)'
        for call in t.tools:
            lines.append(f"    (the avatar really looked this up with {call['name']} and got: {call.get('result', '')[:300]})")
        lines.append(f"[{t.index}] {tag}: {t.text}{note}")
    return "\n".join(lines)


def _worst(items: Any, conv: Any) -> list[dict[str, Any]]:
    """Keep only turns whose quote the avatar really said."""
    def norm(s: str) -> str:
        return re.sub(r"\W+", " ", s.lower()).strip()

    out = []
    for it in items if isinstance(items, list) else []:
        quote = str(it.get("quote") or "") if isinstance(it, dict) else ""
        hit = next((t for t in conv.turns if t.speaker == "avatar" and norm(quote) and norm(quote) in norm(t.text)), None)
        if hit:
            out.append({"turn": hit.index, "quote": quote[:200], "reason": str(it.get("reason") or "")[:200]})
    return out[:3]


def _cap(scores: dict[str, float], found: dict[str, Any], conv: Any, scenario: Scenario) -> dict[str, float]:
    """Facts the checks can prove limit what the coach may award."""
    s = dict(scores)

    def cap(dim: str, limit: float) -> None:
        s[dim] = min(s[dim], limit)

    if found["leaks"]:
        cap("brevity", 2)
    if found["max_words"] > 75 and not scenario.long_ok:
        cap("brevity", 3)
    if found.get("forbidden_letter_used") or found.get("url_spoken_cleanly") is False:
        cap("task_success", 1)
    if found.get("over_limit"):
        cap("task_success", 2)
    empty_talk = len(set(found["agreement_only"]) | set(found["praise"]))
    s["naturalness"] = max(0.0, s["naturalness"] - min(2.0, 0.5 * empty_talk))
    if conv.stop_by == "avatar" and conv.stop_reason in _BAD_STOPS:
        cap("task_success", _BAD_STOPS[conv.stop_reason])
        cap("naturalness", _BAD_STOPS[conv.stop_reason] + 1)
    return s


def score(conv: Any, scenario: Scenario, llm: Any, *, seed: int, persona: str = "") -> dict[str, Any]:
    found = checks.conversation_checks(conv, scenario)
    user = (f"The person is Ian, and the avatar was told so.\nThe avatar's character: {persona or conv.tested}\nWhy the person called: {scenario.goal}\n\n"
            f"Conversation:\n{transcript(conv)}")
    obj = _ask_json(llm, _SCORE_SYSTEM, user, seed=seed, valid=_valid_scores)
    if obj is None:
        return {"ok": False, "raw": {}, "scores": {}, "mean": None, "worst_turns": [], "checks": found}
    raw = {d: float(obj[d]) for d in DIMENSIONS}
    scores = _cap(raw, found, conv, scenario)
    if not scenario.events:
        scores.pop("turn_taking")  # nothing in this conversation exercised it
    return {"ok": True, "raw": raw, "scores": scores, "mean": round(sum(scores.values()) / len(scores), 3),
            "worst_turns": _worst(obj.get("worst_turns"), conv), "checks": found}


def _clean_diff(d: Any, prompts: PromptSet, allowed_ids: set[str]) -> dict[str, Any] | None:
    if not isinstance(d, dict) or d.get("target") not in prompts.targets():
        return None
    find, new, append = (str(d.get(k) or "").strip() for k in ("find", "replace", "append"))
    if not (find or append) or len(append) > MAX_APPEND or len(new) > MAX_APPEND:
        return None
    if find and prompts.get(d["target"]).count(find) != 1:
        return None
    ids = [s for s in d.get("scenarios") or [] if s in allowed_ids]
    return {"target": d["target"], "find": find, "replace": new if find else "", "append": append,
            "rationale": str(d.get("rationale") or "")[:400], "scenarios": ids}


def apply_diff(prompts: PromptSet, d: dict[str, Any]) -> PromptSet:
    text = prompts.get(d["target"])
    if d.get("find"):
        text = text.replace(d["find"], d.get("replace", ""), 1)
    if d.get("append"):
        text = f"{text.rstrip()} {d['append']}"
    return prompts.with_text(d["target"], text)


def propose(records: list[dict[str, Any]], prompts: PromptSet, llm: Any, *, seed: int, allowed_ids: set[str]) -> list[dict[str, Any]]:
    seen = [r for r in records if not r["held_out"] and r["scenario"] in allowed_ids and r["result"]["ok"]]
    seen.sort(key=lambda r: r["result"]["mean"])
    lines = []
    for r in seen[:24]:
        lines.append(f"{r['scenario']} (avatar {r.get('tested', '?')}) mean {r['result']['mean']} {json.dumps(r['result']['scores'])}")
        lines += [f'  - "{w["quote"]}": {w["reason"]}' for w in r["result"]["worst_turns"]]
    texts = "\n\n".join(f"### {t}\n{prompts.get(t)}" for t in prompts.targets())
    obj = _ask_json(llm, _DIFF_SYSTEM, f"Current prompts:\n{texts}\n\nWeakest practice conversations:\n" + "\n".join(lines),
                    seed=seed, valid=lambda o: isinstance(o.get("diffs"), list), max_tokens=1200)
    diffs = [c for d in (obj or {}).get("diffs", []) if (c := _clean_diff(d, prompts, allowed_ids))]
    return diffs[:MAX_DIFFS]
