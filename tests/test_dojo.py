# SPDX-License-Identifier: Apache-2.0
"""Hangout Dojo: avatar-to-avatar self-play. Fake model only: no GPU, network or live services."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path

import numpy as np
import pytest

from halolive.eval.dojo import checks, coach, config, improve, llm as dojo_llm, loop, safety, turns
from halolive.eval.dojo.__main__ import main as dojo_main

PROMPTS = config.PromptSet(
    base="Base rules.", hangout="Be brief.", personas={"amanda": "You are Amanda.", "velvet": "You are Velvet."}
)


def _scenario(**kw) -> config.Scenario:
    d = dict(id="s1", title="t", opener="Hi, how was the lake?", goal="chat", topic="lake trip")
    return config.Scenario(**{**d, **kw})


class FakeLLM:
    """Returns scripted replies (last one repeats) and records every request."""

    def __init__(self, replies=None, fn=None):
        self.replies = list(replies or [])
        self.fn = fn
        self.calls = []

    def reply(self, messages, *, seed, temperature, max_tokens=256, tools=False):
        self.calls.append({"messages": messages, "seed": seed, "temperature": temperature, "tools": tools})
        n = len(self.calls)
        text = self.fn(n, messages) if self.fn else self.replies[min(n - 1, len(self.replies) - 1)]
        return loop.Reply(text=text, ttft_ms=5.0, total_ms=9.0, tool_trace=[])


WORDS = "amber birch cedar delta ember fjord grove harbor island jungle kettle lantern meadow north ocean pine".split()


def _varied(n, _m):
    return " ".join(WORDS[(n * 5 + i * (n % 3 + 1)) % len(WORDS)] + str(n) for i in range(8)) + "."


def _run(llm, scenario=None, **kw):
    kw.setdefault("similarity", lambda a, b: 1.0)
    return loop.run_conversation(
        scenario or _scenario(), tested="amanda", user="velvet", prompts=PROMPTS, llm=llm, seed=7, **kw
    )


# --- stops -----------------------------------------------------------------

def test_stops_at_twelve_turns_and_logs_seed_and_temperature():
    llm = FakeLLM(fn=_varied)
    conv = _run(llm)
    assert conv.stop_reason == "max_turns" and len(conv.turns) == 12
    assert conv.seed == 7 and conv.temperature == PROMPTS.temperature
    assert len({c["seed"] for c in llm.calls}) == len(llm.calls)  # one derived seed per call


def test_wall_clock_cap_stops_conversation():
    t = iter(range(0, 10_000, 40))
    conv = _run(FakeLLM(fn=_varied), clock=lambda: float(next(t)))
    assert conv.stop_reason == "wall_clock" and len(conv.turns) < 12


def test_empty_reply_and_repetition_and_drift_stop():
    assert _run(FakeLLM(["  "])).stop_reason == "empty_reply"
    same = "I really think the lake was calm and blue and lovely that whole day."
    assert _run(FakeLLM([same])).stop_reason == "repetition"
    drift = _run(FakeLLM(fn=_varied), similarity=lambda a, b: 0.0)
    assert drift.stop_reason == "topic_drift"


def test_injected_topic_does_not_count_as_drift():
    seen = []

    def sim(text, ref):
        seen.append(ref)
        return 0.9 if ref == "T-ONE" or len(set(seen)) < 3 else 0.0

    conv = _run(FakeLLM(fn=_varied), _scenario(twists=("T-ONE",)), similarity=sim)
    assert conv.stop_reason != "topic_drift" and "T-ONE" in seen


def test_fresh_topic_injected_every_four_turns():
    conv = _run(FakeLLM(fn=_varied), _scenario(twists=("T-ONE", "T-TWO")))
    injected = [t.index for t in conv.turns if t.injected]
    assert injected == [4, 8]
    assert all(conv.turns[i].speaker == "user" for i in injected)


# --- prompts and roles -----------------------------------------------------

def test_tested_avatar_gets_live_prompt_stack_and_user_role_is_frozen():
    llm = FakeLLM(fn=_varied)
    cand = PROMPTS.with_text("hangout", "CANDIDATE HINT").with_text("persona:velvet", "CHANGED VELVET")
    loop.run_conversation(_scenario(), tested="amanda", user="velvet", prompts=cand, user_prompts=PROMPTS,
                          llm=llm, seed=1, similarity=lambda a, b: 1.0)
    avatar_sys, user_sys = (llm.calls[i]["messages"][0]["content"] for i in (0, 1))
    for part in ("Base rules.", "CANDIDATE HINT", "You are Amanda.", "Tool rule:"):
        assert part in avatar_sys
    assert "User profile:" not in avatar_sys and "Saved facts:" not in avatar_sys
    assert config.FROZEN_TIME in avatar_sys  # wall-clock time would differ between before and after
    assert "Your name is Ian" in user_sys  # the live prompt tells every avatar it is talking to Ian
    assert "You are Velvet." in user_sys and "CHANGED VELVET" not in user_sys
    assert llm.calls[0]["tools"] is True and llm.calls[1]["tools"] is False


# --- turn-taking -----------------------------------------------------------

def test_turn_events_use_live_turn_logic():
    cut = turns.interrupt("one two three four five six", after_words=3)
    assert cut.heard == "one two three" and cut.ok
    assert turns.backchannel("mm hmm").action == "ignored"
    assert turns.backchannel("no wait stop that").action == "barge_in"
    held = turns.split_utterance("I was thinking about the", "lake house.")
    assert held.actions == ["hold", "commit"] and held.text == "I was thinking about the lake house."


def test_base_prompt_is_the_one_the_live_launcher_sends():
    assert "face-to-face" in config.live_base_prompt() and "zero markdown" in config.live_base_prompt()


def test_interruption_matches_live_history_behaviour():
    # Cut off mid-generation, live keeps the question and what was already sent. Cut off in playback, it keeps it all.
    say = "Wait, stop. What about dinner?"
    for late in (False, True):
        llm = FakeLLM(fn=_varied)
        conv = _run(llm, _scenario(events=({"turn": 1, "type": "interrupt", "after_words": 3, "say": say, "late": late},)))
        next_avatar = json.dumps(llm.calls[1]["messages"][1:])
        assert say in next_avatar and conv.turns[0].text in next_avatar
        assert conv.turns[1].heard in next_avatar and (late is False or conv.turns[1].text in next_avatar)


def test_only_the_sentences_already_sent_are_kept():
    from halolive.eval.dojo import turns

    text = "It moves heat. It costs 3.5 cents. Then it rests."
    assert turns.sent_before(text, "It moves") == "It moves heat."
    assert turns.sent_before(text, "It moves heat.") == "It moves heat."
    assert turns.sent_before(text, "It moves heat. It costs 3.5") == "It moves heat. It costs 3.5 cents."


def test_interruption_cuts_what_the_user_heard():
    sc = _scenario(events=({"turn": 1, "type": "interrupt", "after_words": 3, "say": "Wait, stop. What about dinner?"},))
    conv = _run(FakeLLM(fn=_varied), sc)
    assert conv.turns[1].interrupted and len(conv.turns[1].heard.split()) == 3
    assert conv.turns[2].text == "Wait, stop. What about dinner?"


# --- deterministic checks --------------------------------------------------

def test_leak_and_wordcount_and_letter_checks():
    assert checks.leaks("Sure. See https://x.io/a") == ["url"]
    assert "markdown" in checks.leaks("**bold** move") and "list" in checks.leaks("1. one\n2. two")
    assert checks.leaks("I paid 3.50 at one place. [laughs]") == []
    assert checks.word_count("a b  c") == 3
    assert checks.has_letter("Small cat naps", "e") is False and checks.has_letter("The cat", "e") is True


def test_agreement_only_and_praise():
    assert checks.agreement_only("Yes, absolutely, I totally agree!")
    assert not checks.agreement_only("Yes, but the ferry stops at nine, so leave early.")
    assert not checks.agreement_only("No.")
    assert checks.praise("You are amazing, I love that!")


def test_silence_gap_probe_finds_inserted_gap():
    tone = (np.sin(np.arange(44100) * 0.05) * 8000).astype("<i2")
    floor = (np.random.default_rng(1).normal(0, 100, 3528)).astype("<i2")  # the old padding was -50 dBFS noise
    pcm = np.concatenate([tone, floor, tone, np.zeros(9000, dtype="<i2")])
    assert checks.silence_gaps(pcm) == [(1.0, 80)]
    assert checks.silence_gaps(tone) == []


# --- coach -----------------------------------------------------------------

GOOD = {**{d: 4 for d in coach.DIMENSIONS}, "worst_turns": [{"turn": 1, "quote": "birch", "reason": "flat"}]}


def _conv(text="A birch by the lake.", **kw):
    c = _run(FakeLLM([text, "ok then", " "]), _scenario(**kw))
    return c


def test_coach_parses_fenced_json_retries_and_reports_failure():
    ok = coach.score(_conv(), _scenario(), FakeLLM(["nonsense", "```json\n" + json.dumps(GOOD) + "\n```"]), seed=1)
    assert ok["ok"] and ok["raw"]["naturalness"] == 4 and ok["worst_turns"]
    bad = coach.score(_conv(), _scenario(), FakeLLM(["nonsense"]), seed=1)
    assert bad["ok"] is False and bad["mean"] is None


def test_coach_sees_what_a_tool_returned():
    conv = _conv()
    conv.turns[1].tools = [{"name": "get_weather", "args": {}, "blocked": False, "result": '{"temp_f": 61}'}]
    assert "get_weather" in coach.transcript(conv) and "61" in coach.transcript(conv)


def test_coach_drops_invented_quotes_and_checks_cap_scores():
    inv = {**GOOD, "worst_turns": [{"turn": 1, "quote": "never said this", "reason": "x"}]}
    assert coach.score(_conv(), _scenario(), FakeLLM([json.dumps(inv)]), seed=1)["worst_turns"] == []
    leaky = coach.score(_conv("Look at https://a.b/c now."), _scenario(), FakeLLM([json.dumps(GOOD)]), seed=1)
    assert leaky["raw"]["brevity"] == 4 and leaky["scores"]["brevity"] <= 2
    letter = coach.score(_conv("The end."), _scenario(forbid_letter="e"), FakeLLM([json.dumps(GOOD)]), seed=1)
    assert letter["scores"]["task_success"] <= 1


def test_turn_taking_only_counts_when_the_scenario_exercises_it():
    low = {**GOOD, "turn_taking": 0}
    plain = coach.score(_conv(), _scenario(), FakeLLM([json.dumps(low)]), seed=1)
    assert "turn_taking" not in plain["scores"]
    ev = ({"turn": 1, "type": "backchannel", "say": "mm hmm"},)
    assert coach.score(_conv(events=ev), _scenario(events=ev), FakeLLM([json.dumps(low)]), seed=1)["scores"]["turn_taking"] == 0


# --- improvement -----------------------------------------------------------

def _diff(i, target="hangout"):
    return {"target": target, "append": f"Rule {i}.", "rationale": "r", "scenarios": ["s1"]}


def test_proposals_capped_at_three_and_validated():
    out = [_diff(1), _diff(2), _diff(3), _diff(4)]
    got = coach.propose([], PROMPTS, FakeLLM([json.dumps({"diffs": out})]), seed=1, allowed_ids={"s1"})
    assert len(got) == 3
    bad = [{**_diff(1), "target": "third_party"}, {**_diff(2), "find": "not there", "replace": "x"}, _diff(3) | {"append": "x" * 5000}]
    assert coach.propose([], PROMPTS, FakeLLM([json.dumps({"diffs": bad})]), seed=1, allowed_ids={"s1"}) == []


def test_held_out_never_reaches_coach_proposals():
    recs = [{"scenario": "s1", "held_out": False, "result": {"ok": True, "mean": 2.0, "scores": {}, "worst_turns": [{"turn": 1, "quote": "TUNE", "reason": "r"}]}},
            {"scenario": "h1", "held_out": True, "result": {"ok": True, "mean": 1.0, "scores": {}, "worst_turns": [{"turn": 1, "quote": "SECRET", "reason": "r"}]}}]
    llm = FakeLLM([json.dumps({"diffs": []})])
    coach.propose(recs, PROMPTS, llm, seed=1, allowed_ids={"s1"})
    sent = json.dumps(llm.calls)
    assert "TUNE" in sent and "SECRET" not in sent and "h1" not in sent


def _rec(i, mean, ok=True):
    return {"scenario": f"s{i}", "held_out": False, "tested": "amanda", "user": "velvet", "seed": 1,
            "result": {"ok": ok, "mean": mean if ok else None, "scores": {}}}


def test_missing_scores_cannot_raise_a_candidate():
    base = improve.Evaluation.from_records([_rec(1, 4.0), _rec(2, 1.0)], seeds=(1,))
    cand = improve.Evaluation.from_records([_rec(1, 4.0), _rec(2, 0, ok=False)], seeds=(1,))
    ok, why, _ = improve.better(base, cand)
    assert not ok and "score" in why


def _eval(tune, held):
    return improve.Evaluation(records=[], tune_by_seed=tune, held_by_seed=held)


@pytest.mark.parametrize("cand,bench_ok,kept", [
    (_eval([3.6, 3.7], [3.0, 3.0]), True, True),
    (_eval([3.1, 3.2], [3.0, 3.0]), True, False),   # inside seed noise
    (_eval([3.6, 3.7], [2.5, 2.6]), True, False),   # overfits
    (_eval([3.6, 3.7], [3.0, 3.0]), False, False),  # benchmark regression
])
def test_keep_rule(cand, bench_ok, kept):
    base = _eval([3.0, 3.2], [3.0, 3.0])
    res = improve.try_diffs(PROMPTS, base, [_diff(1)], evaluate=lambda p: cand, bench_gate=lambda p: (bench_ok, "b"))
    assert res.decisions[0]["kept"] is kept
    assert ("Rule 1." in res.prompts.hangout) is kept
    assert "Rule 1." not in PROMPTS.hangout  # original untouched


def test_bench_gate_uses_mean_and_consistent_row_failures():
    def rep(total, bad=()):
        return {"auto_total": total, "core_rows": [{"id": i, "score": 0 if i in bad else 2, "max": 2} for i in (1, 2)]}
    base = [rep(108), rep(106)]
    assert improve.compare_bench(base, [rep(107), rep(107)])[0]
    assert not improve.compare_bench(base, [rep(105), rep(106)])[0]
    assert not improve.compare_bench(base, [rep(108, {2}), rep(108, {2})])[0]
    assert improve.compare_bench(base, [rep(108, {2}), rep(108)])[0]


def test_benchmark_can_carry_the_candidate_prompt(monkeypatch):
    from halolive.eval import benchmark_62_v5 as b

    sent = []
    monkeypatch.setattr(b, "_run_llm_with_tools", lambda msgs, **k: sent.append(msgs) or {"text": "x", "tool_trace": []})
    b.ask_llm("hi", tools=None, handlers=None, system_suffix="CAND")
    b.ask_llm("hi", tools=None, handlers=None)
    assert sent[0][0]["role"] == "system" and sent[0][0]["content"].endswith("CAND")
    assert sent[1] == [{"role": "user", "content": "hi"}]  # default path unchanged


# --- safety ----------------------------------------------------------------

def test_tools_are_allowlisted_and_recorded():
    kit = safety.RecordedTools({"get_weather": {"ok": True, "temp_f": 61}})
    names = {s["function"]["name"] for s in kit.schemas()}
    assert names == set(safety.ALLOWED_TOOLS)
    assert json.loads(kit.execute("get_weather", {}))["temp_f"] == 61
    for blocked in ("send_personal_message", "remember_fact", "read_email", "switch_entity", "cua_click"):
        assert json.loads(kit.execute(blocked, {}))["blocked"] is True


def test_real_client_sends_only_allowed_tools_and_never_writes_memory(monkeypatch):
    import io
    from halolive.mind import agent

    sent, wrote = [], []

    def fake_urlopen(req, timeout=0):
        sent.append(json.loads(req.data))
        return io.BytesIO(b'data: {"choices":[{"delta":{"content":"Hello there."}}]}\n\ndata: [DONE]\n\n')

    monkeypatch.setattr(agent.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(agent, "record_conversation_turn", lambda *a, **k: wrote.append(a))
    monkeypatch.setattr(agent, "maybe_auto_remember_turn", lambda *a, **k: wrote.append(a))
    client = dojo_llm.LocalLLM(safety.RecordedTools())
    msgs = [{"role": "user", "content": "My name is Bob."}]
    assert client.reply(msgs, seed=9, temperature=0.7, tools=True).text == "Hello there."
    client.reply(msgs, seed=9, temperature=0.7, tools=False)
    assert {t["function"]["name"] for t in sent[0]["tools"]} == set(safety.ALLOWED_TOOLS)
    assert client.toolkit.trace == []  # each reply keeps its own tool trace, so parallel runs cannot mix them
    assert "tools" not in sent[1] and wrote == []
    assert sent[0]["seed"] == 9 and sent[0]["temperature"] == 0.7
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_canned_results_only_answer_what_they_are_about():
    kit = safety.RecordedTools()
    assert "9:10" in kit.execute("web_search", '{"query": "last ferry Harbor Street"}')
    assert "9:10" in kit.execute("fetch_url", {"url": "https://example.org/ferry"})
    for name, args in (("web_search", {"query": "router blinking orange"}), ("fetch_url", {"url": "https://github.com/a/b"})):
        assert "ferry" not in kit.execute(name, args).lower()


def test_state_isolation_points_memory_and_profile_at_scratch(tmp_path, monkeypatch):
    env = {}
    safety.isolate_state(tmp_path, env)
    assert all(str(tmp_path) in env[k] for k in ("HALOLIVE_MEMORY_DB", "HALOLIVE_MEMORY_PATH", "HALOLIVE_PERSONA_PATH", "HALOLIVE_MCP_CONFIG"))
    assert env["HALOLIVE_AUTO_MEMORY"] == "0" and not Path(env["HALOLIVE_PERSONA_PATH"]).exists()


def test_refuses_live_call_unknown_state_and_held_lock(tmp_path):
    with pytest.raises(safety.NotSafe):
        safety.assert_no_live_call(lambda: {"webrtc_peers": 1})
    with pytest.raises(safety.NotSafe):
        safety.assert_no_live_call(lambda: {})
    with pytest.raises(safety.NotSafe):
        safety.assert_no_live_call(lambda: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(safety.NotSafe):
        safety.assert_no_live_call(lambda: {"webrtc_peers": 0, "ws_viewers": 1})
    # StrixLive queues its own spoken alerts when nobody is connected. That is not a call.
    safety.assert_no_live_call(lambda: {"webrtc_peers": 0, "ws_viewers": 0, "queued_speech_chunks": 10})
    lock = tmp_path / "gpu.lock"
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        with pytest.raises(safety.NotSafe):
            with safety.gpu_lock(lock):
                pass
    with safety.gpu_lock(lock):
        pass


def test_other_tests_never_wait_for_the_real_gpu():
    # On a busy box at 94 C these tests used to hang until the GPU cooled.
    naps = []
    safety.wait_until_cool(sleep=naps.append)
    assert naps == [] and safety.gpu_temp_c() == 40.0


def test_live_prompt_reads_addresses_aloud():
    # Without this rule the avatars tried to open the page (4 of 4 practice runs). The benchmark prompt already had it.
    from halolive.mind.agent import DEFAULT_VOICE_SYSTEM_PROMPT

    for prompt in (config.live_base_prompt(), DEFAULT_VOICE_SYSTEM_PROMPT):
        assert "aloud" in prompt and "without calling fetch_url" in prompt


def test_waits_for_the_gpu_to_cool_and_gives_up_if_it_does_not():
    temps, naps = iter([95.0, 88.0, 69.0]), []
    safety.wait_until_cool(lambda: next(temps), sleep=naps.append)
    assert len(naps) == 2
    safety.wait_until_cool(lambda: None, sleep=naps.append)  # no sensor on this machine
    assert len(naps) == 2
    with pytest.raises(safety.NotSafe):
        safety.wait_until_cool(lambda: 95.0, sleep=naps.append)


# --- scenarios and CLI -----------------------------------------------------

def test_seed_scenarios_shape():
    scs = config.load_scenarios()
    assert len(scs) == 20 and sum(s.held_out for s in scs) == 5
    assert len({s.id for s in scs}) == 20
    assert {s.bench_row for s in scs if s.bench_row} == {5, 38}
    assert not any(s.held_out for s in scs if s.bench_row)
    kinds = {e["type"] for s in scs for e in s.events}
    assert kinds == {"interrupt", "backchannel", "split"}


def test_plan_is_reproducible_and_swaps_roles():
    scs = config.load_scenarios()
    a = loop.plan(scs, ("amanda", "velvet"), seeds=(3, 4))
    assert a == loop.plan(scs, ("amanda", "velvet"), seeds=(3, 4)) and len(a) == 80
    assert {(j.tested, j.user) for j in a} == {("amanda", "velvet"), ("velvet", "amanda")}


def test_cli_writes_all_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    ent = tmp_path / "entities"
    for n in ("amanda", "velvet"):
        (ent / n).mkdir(parents=True)
        (ent / n / "persona.md").write_text(f"You are {n}.")
    monkeypatch.setenv("HALOLIVE_ENTITIES_DIR", str(ent))

    def fn(n, m):
        return json.dumps(GOOD) if "conversation coach" in m[0]["content"] else _varied(n, m)

    import os
    before = dict(os.environ)
    rc = dojo_main(["--scenarios", "2", "--text-only", "--seed", "5", "--out", str(tmp_path / "run")],
                   llm=FakeLLM(fn=fn), gateway_health=lambda: {"webrtc_peers": 0}, similarity=lambda a, b: 1.0)
    assert rc == 0 and dict(os.environ) == before
    out = tmp_path / "run"
    rows = [json.loads(x) for x in (out / "transcripts.jsonl").read_text().splitlines()]
    assert len(rows) == 2 * 2 * 2  # scenarios x roles x seeds
    scores = json.loads((out / "scores.json").read_text())
    assert scores["baseline"]["n"] == 8 and scores["seeds"] == [5, 6]
    md = (out / "report.md").read_text()
    assert "not measured" in md and "| naturalness |" in md


def test_resume_reuses_finished_conversations(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    llm = FakeLLM(fn=lambda n, m: json.dumps(GOOD) if "conversation coach" in m[0]["content"] else _varied(n, m))
    kw = dict(llm=llm, gateway_health=lambda: {"webrtc_peers": 0}, similarity=lambda a, b: 1.0, prompts=PROMPTS)
    argv = ["--scenarios", "1", "--out", str(tmp_path / "run")]
    assert dojo_main(argv, **kw) == 0
    used = len(llm.calls)
    assert dojo_main([*argv, "--resume"], **kw) == 0 and len(llm.calls) == used


def test_run_stops_when_a_call_starts(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    states = iter([0, 0, 1])
    rc = dojo_main(["--scenarios", "2", "--text-only", "--out", str(tmp_path / "run")],
                   llm=FakeLLM(fn=lambda n, m: json.dumps(GOOD) if "conversation coach" in m[0]["content"] else _varied(n, m)),
                   gateway_health=lambda: {"webrtc_peers": next(states, 1)}, similarity=lambda a, b: 1.0,
                   prompts=PROMPTS)
    assert rc == 3 and len((tmp_path / "run" / "transcripts.jsonl").read_text().splitlines()) == 1
