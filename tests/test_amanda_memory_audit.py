# SPDX-License-Identifier: Apache-2.0
"""Reproducible 32-check audit suite mapping 1:1 to Evidence/Memory checks.csv + seeded 3-call continuity."""

from __future__ import annotations

import http.server
import io
import json
import sqlite3
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import halolive.mind.memory as mem
from halolive.engine.backends import MockBackend
from halolive.engine.server import serve
from halolive.mind.agent import stream_chat_with_tools
from halolive.mind.tools import execute_tool


@pytest.fixture(autouse=True)
def _clean_memory_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALOLIVE_EMBED_MODEL", "off")
    monkeypatch.setenv("HALOLIVE_AUTO_MEMORY", "1")
    monkeypatch.setenv("HALOLIVE_EPISODE_IDLE_S", "0")
    monkeypatch.setenv("HALOLIVE_MEMORY_DB", str(tmp_path / "memory.sqlite"))
    monkeypatch.setenv("HALOLIVE_MEMORY_PATH", str(tmp_path / "memory.json"))
    monkeypatch.setenv("HALOLIVE_PERSONA_PATH", str(tmp_path / "persona.md"))
    with mem._MEM_LOCK:
        for buf in mem._SESSION_BUFFERS.values():
            t = buf.get("timer")
            if t is not None:
                t.cancel()
        mem._SESSION_BUFFERS.clear()
        mem._PRIVATE_SESSIONS.clear()
        mem._ACTIVE_ENTITY = "amanda"
        mem._ACTIVE_SESSION_ID = ""
        mem._ACTIVE_PERSONA_PATH = None
        mem._ACTIVE_MOOD = "warm"
        if hasattr(mem, "_SESSION_PRIVACY_GEN"):
            mem._SESSION_PRIVACY_GEN.clear()
        if hasattr(mem, "_DELETED_SESSION_IDS"):
            mem._DELETED_SESSION_IDS.clear()


def test_check_01_named_dog_extraction() -> None:
    facts = mem.extract_durable_facts_from_turn("My dog's name is Baxter.")
    assert ("dog_name", "Baxter") in facts


def test_check_02_negated_preference_no_extraction() -> None:
    assert mem.extract_durable_facts_from_turn("Don't remember that I prefer espresso.") == []


def test_check_03_two_independent_preferences_coexist() -> None:
    facts = mem.extract_durable_facts_from_turn(
        "I prefer working in the morning. I prefer coffee with a little cream, no sugar."
    )
    assert len(facts) == 2
    for k, v in facts:
        mem.remember_fact(k, v)
    loaded = mem.load_memory()
    assert len(loaded) == 2


def test_check_04_single_word_search_excludes_unrelated() -> None:
    mem.remember_fact("dog_name", "Baxter")
    mem.remember_fact("preference_coffee_little_cream", "coffee with a little cream, no sugar")
    res = mem.recall_memory("coffee")
    assert "preference_coffee_little_cream" in res["facts"]
    assert "dog_name" not in res["facts"]


def test_check_05_equivalent_writes_collapse_into_one_entry() -> None:
    mem.remember_fact("dog_name", "Baxter")
    mem.maybe_auto_remember_turn("I prefer working in the morning. I prefer coffee with a little cream, no sugar.")
    mem.remember_fact("coffee_preference", "Coffee with a little cream, no sugar", category="preference")
    loaded = mem.load_memory()
    coffee_keys = [k for k in loaded if "coffee" in k.lower()]
    assert len(coffee_keys) == 1
    assert loaded[coffee_keys[0]] == "Coffee with a little cream, no sugar"


def test_check_06_exact_key_delete_clears_equivalent_preference() -> None:
    mem.remember_fact("dog_name", "Baxter")
    mem.maybe_auto_remember_turn("I prefer working in the morning. I prefer coffee with a little cream, no sugar.")
    mem.remember_fact("coffee_preference", "Coffee with a little cream, no sugar", category="preference")
    res = mem.forget_fact("coffee_preference")
    assert res["removed"] is True
    remaining = mem.load_memory()
    assert not any("coffee" in k.lower() for k in remaining)
    assert remaining.get("dog_name") == "Baxter"
    assert remaining.get("preference_working_morning") == "working in the morning"


def test_check_07_topic_delete_clears_remaining_coffee_preserves_dog() -> None:
    mem.remember_fact("dog_name", "Baxter")
    mem.remember_fact("preference_working_morning", "working in the morning")
    mem.remember_fact("coffee_preference", "Coffee with a little cream, no sugar")
    mem.forget_fact("coffee")
    remaining = mem.load_memory()
    assert not any("coffee" in k.lower() for k in remaining)
    assert remaining.get("dog_name") == "Baxter"
    assert remaining.get("preference_working_morning") == "working in the morning"


def test_check_08_broad_topic_delete_preserves_coffee_grinder() -> None:
    mem.remember_fact("default_drink", "earl grey")
    mem.remember_fact("coffee_preference", "black coffee")
    mem.remember_fact("coffee_grinder", "burr setting 4 for pour over")
    mem.forget_fact("coffee")
    remaining = mem.load_memory()
    assert "coffee_preference" not in remaining
    assert remaining.get("coffee_grinder") == "burr setting 4 for pour over"
    assert remaining.get("default_drink") == "earl grey"


def test_check_09_retrieval_respects_avatar_scope() -> None:
    mem.remember_fact("favorite_drink", "coffee", scope="amanda")
    mem.remember_fact("secret_velvet", "sparkling water", scope="velvet")
    amanda_mem = mem.load_memory(entity="amanda")
    assert amanda_mem.get("favorite_drink") == "coffee"
    assert "secret_velvet" not in amanda_mem


def test_check_10_unscoped_delete_preserves_other_avatar_fact() -> None:
    mem.remember_fact("favorite_drink", "coffee", scope="amanda")
    mem.remember_fact("favorite_drink", "matcha", scope="velvet")
    mem.set_active_entity("amanda")
    mem.forget_fact("favorite_drink")
    assert "favorite_drink" not in mem.load_memory(entity="amanda")
    assert mem.load_memory(entity="velvet").get("favorite_drink") == "matcha"


def test_check_11_scoped_topic_delete_preserves_other_avatar() -> None:
    mem.remember_fact("taste", "savory snacks", scope="amanda")
    mem.remember_fact("breakfast", "savory oats", scope="velvet")
    mem.forget_fact("savory", scope="amanda")
    assert "taste" not in mem.load_memory(entity="amanda")
    assert mem.load_memory(entity="velvet").get("breakfast") == "savory oats"


def test_check_12_deletion_keeps_forgotten_fact_out_of_context_including_summaries() -> None:
    mem.remember_fact("coffee_preference", "coffee with a little cream")
    mem.save_episode(
        session_id="call-coffee-1",
        entity="amanda",
        summary="The caller likes coffee with a little cream and is shipping Monday.",
        open_loops="Finish pier reflections",
        topics="coffee, Midnight Harbor",
        turn_count=4,
    )
    mem.forget_fact("coffee_preference")
    ctx = mem.load_context_block(query="coffee cream", entity="amanda")
    assert "little cream" not in ctx.lower()
    assert "coffee with a little cream" not in ctx.lower()
    assert "shipping monday" in ctx.lower()


def test_check_13_two_saves_default_runtime_session_keep_distinct_episodes() -> None:
    mem.set_active_entity("amanda")
    mem.record_conversation_turn("First call: lighting reflections.", "Sounds good.")
    mem.summarize_session_now(entity="amanda")

    mem.record_conversation_turn("Second call: ferry disappears on reload.", "Let's check save state.")
    mem.summarize_session_now(entity="amanda")

    eps = mem.list_episodes(entity="amanda")
    assert len(eps) == 2
    assert len({e["session_id"] for e in eps}) == 2


def test_check_14_deleting_episode_removes_from_active_retrieval() -> None:
    res = mem.save_episode(
        session_id="ep-del-1",
        entity="amanda",
        summary="Discussed Midnight Harbor shader flicker.",
        turn_count=3,
    )
    mem.delete_episode(res["id"])
    assert mem.list_episodes(entity="amanda") == []


def test_check_15_private_mode_blocks_auto_storage_and_buffering() -> None:
    mem.set_session_private(True, session_id="priv-1")
    saved = mem.maybe_auto_remember_turn("My favorite color is blue.", session_id="priv-1")
    mem.record_conversation_turn("My favorite drink is tea.", "Noted.", session_id="priv-1")
    sum_res = mem.summarize_session_now(session_id="priv-1", entity="amanda")
    assert saved == []
    assert mem.load_memory() == {}
    assert sum_res["ok"] is False


def test_check_16_explicit_tool_write_respects_private_session() -> None:
    sid = mem.active_session_id()
    mem.set_session_private(True, session_id=sid)
    raw = execute_tool("remember_fact", {"key": "drink", "value": "orange juice"})
    res = json.loads(raw)
    assert res.get("ok") is False
    assert "drink" not in mem.load_memory()


def test_check_17_auto_memory_off_blocks_fact_extraction() -> None:
    mem.update_memory_settings(auto_memory_enabled=False)
    saved = mem.maybe_auto_remember_turn("My name is Dana.")
    assert saved == []
    assert mem.load_memory() == {}


def test_check_18_auto_memory_off_stops_summary_buffering() -> None:
    mem.update_memory_settings(auto_memory_enabled=False)
    mem.record_conversation_turn("I prefer red mugs.", "Got it.")
    with mem._MEM_LOCK:
        total_buffered = sum(len(b.get("turns") or []) for b in mem._SESSION_BUFFERS.values())
    assert total_buffered == 0


def test_check_19_auto_memory_off_prevents_summary_of_buffered_turn() -> None:
    mem.update_memory_settings(auto_memory_enabled=False)
    mem.record_conversation_turn("I prefer red mugs.", "Got it.", entity="amanda")
    res = mem.summarize_session_now(entity="amanda")
    assert res.get("ok") is False
    assert mem.list_episodes(entity="amanda") == []


def test_check_20_capacity_eviction_drops_oldest_not_alpha() -> None:
    mem.remember_fact("aaa_second", "second value")
    mem.remember_fact("zzz_oldest", "oldest value")
    db = mem.default_memory_db_path()
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE facts SET updated_at = '2020-01-01T00:00:00+00:00' WHERE key = 'zzz_oldest'")
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('max_facts', '10')")
    conn.commit()
    conn.close()
    for i in range(9):
        mem.remember_fact(f"filler_{i:02d}", f"val {i}")
    loaded = mem.load_memory()
    assert len(loaded) == 10
    assert "zzz_oldest" not in loaded
    assert "aaa_second" in loaded


def test_check_21_direct_query_finds_newest_fact_at_capacity() -> None:
    db = mem.default_memory_db_path()
    for i in range(10):
        mem.remember_fact(f"k_{i:02d}", f"value {i}")
    conn = sqlite3.connect(str(db))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('max_facts', '10')")
    conn.commit()
    conn.close()
    mem.remember_fact("newest_fact", "nebula lantern token")
    res = mem.recall_memory("nebula lantern")
    assert res["facts"].get("newest_fact") == "nebula lantern token"


def _make_fake_mind_server(captured_bodies: list[dict], tool_call_payload: dict | None = None):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(n).decode())
            captured_bodies.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if tool_call_payload is not None and len(captured_bodies) == 1 and body.get("tools"):
                ev1 = {"choices": [{"index": 0, "delta": {"tool_calls": [tool_call_payload]}}]}
                self.wfile.write(f"data: {json.dumps(ev1)}\n\ndata: [DONE]\n\n".encode())
                return
            if not body.get("stream"):
                self.wfile.write(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())
                return
            ev = {"choices": [{"index": 0, "delta": {"content": "Understood."}}]}
            self.wfile.write(f"data: {json.dumps(ev)}\n\ndata: [DONE]\n\n".encode())

        def log_message(self, *_args) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd


def test_check_22_nomemory_header_excludes_stored_facts_from_context(monkeypatch: pytest.MonkeyPatch) -> None:
    mem.remember_fact("favorite_mug", "cobalt speckled ceramic")
    captured: list[dict] = []
    mind = _make_fake_mind_server(captured)
    monkeypatch.setenv("HALOLIVE_MIND_URL", f"http://127.0.0.1:{mind.server_address[1]}/v1")
    monkeypatch.setenv("HALOLIVE_MIND_MODEL", "fake")
    eng = serve(MockBackend(), "127.0.0.1", 0)
    et = threading.Thread(target=eng.serve_forever, daemon=True)
    et.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{eng.server_address[1]}/v1/chat/completions",
            data=json.dumps({
                "model": "fake",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            }).encode(),
            headers={"Content-Type": "application/json", "X-StrixLive-NoMemory": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read()
        sys_txt = " ".join(
            str(m.get("content") or "")
            for m in captured[0]["messages"]
            if m.get("role") == "system"
        )
        assert "cobalt speckled ceramic" not in sys_txt
    finally:
        eng.shutdown()
        eng.server_close()
        mind.shutdown()
        mind.server_close()


def test_check_23_nomemory_header_excludes_memory_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []
    mind = _make_fake_mind_server(captured)
    monkeypatch.setenv("HALOLIVE_MIND_URL", f"http://127.0.0.1:{mind.server_address[1]}/v1")
    monkeypatch.setenv("HALOLIVE_MIND_MODEL", "fake")
    eng = serve(MockBackend(), "127.0.0.1", 0)
    et = threading.Thread(target=eng.serve_forever, daemon=True)
    et.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{eng.server_address[1]}/v1/chat/completions",
            data=json.dumps({
                "model": "fake",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            }).encode(),
            headers={"Content-Type": "application/json", "X-StrixLive-NoMemory": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read()
        tool_names = [str((t.get("function") or {}).get("name") or "") for t in (captured[0].get("tools") or [])]
        for forbidden in ("remember_fact", "forget_fact", "recall_memory", "set_conversation_privacy"):
            assert forbidden not in tool_names
    finally:
        eng.shutdown()
        eng.server_close()
        mind.shutdown()
        mind.server_close()


def test_check_24_nomemory_header_suppresses_auto_facts_and_summaries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []
    mind = _make_fake_mind_server(captured)
    monkeypatch.setenv("HALOLIVE_MIND_URL", f"http://127.0.0.1:{mind.server_address[1]}/v1")
    monkeypatch.setenv("HALOLIVE_MIND_MODEL", "fake")
    eng = serve(MockBackend(), "127.0.0.1", 0)
    et = threading.Thread(target=eng.serve_forever, daemon=True)
    et.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{eng.server_address[1]}/v1/chat/completions",
            data=json.dumps({
                "model": "fake",
                "stream": True,
                "messages": [{"role": "user", "content": "My favorite color is crimson."}],
            }).encode(),
            headers={"Content-Type": "application/json", "X-StrixLive-NoMemory": "1"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read()
        time.sleep(0.1)
        assert mem.load_memory() == {}
        assert mem.list_episodes(entity="amanda") == []
    finally:
        eng.shutdown()
        eng.server_close()
        mind.shutdown()
        mind.server_close()


def test_check_25_nomemory_blocks_requested_explicit_write(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []
    tc = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "remember_fact", "arguments": json.dumps({"key": "color", "value": "emerald"})},
    }
    mind = _make_fake_mind_server(captured, tool_call_payload=tc)
    try:
        list(
            stream_chat_with_tools(
                f"http://127.0.0.1:{mind.server_address[1]}/v1/chat/completions",
                {"Content-Type": "application/json"},
                {"model": "fake", "messages": [{"role": "user", "content": "Remember that my color is emerald."}]},
                no_memory=True,
            )
        )
        assert "color" not in mem.load_memory()
    finally:
        mind.shutdown()
        mind.server_close()


def test_check_26_disabling_auto_saving_prevents_idle_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HALOLIVE_EPISODE_IDLE_S", "0.15")
    mem.record_conversation_turn("Turn one about Midnight Harbor.", "Reply one.", entity="amanda")
    mem.record_conversation_turn("Turn two about pier shader.", "Reply two.", entity="amanda")
    # Now disable automatic memory before timer fires
    mem.update_memory_settings(auto_memory_enabled=False)
    time.sleep(0.30)
    assert mem.list_episodes(entity="amanda") == []


def test_check_27_private_session_prevents_tool_write_through_chat_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    sid = mem.active_session_id()
    mem.set_session_private(True, session_id=sid)
    captured: list[dict] = []
    tc = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "remember_fact", "arguments": json.dumps({"key": "paint", "value": "ultramarine"})},
    }
    mind = _make_fake_mind_server(captured, tool_call_payload=tc)
    monkeypatch.setenv("HALOLIVE_MIND_URL", f"http://127.0.0.1:{mind.server_address[1]}/v1")
    monkeypatch.setenv("HALOLIVE_MIND_MODEL", "fake")
    eng = serve(MockBackend(), "127.0.0.1", 0)
    et = threading.Thread(target=eng.serve_forever, daemon=True)
    et.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{eng.server_address[1]}/v1/chat/completions",
            data=json.dumps({
                "model": "fake",
                "stream": True,
                "messages": [{"role": "user", "content": "Remember that my paint is ultramarine."}],
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            r.read()
        assert "paint" not in mem.load_memory()
    finally:
        eng.shutdown()
        eng.server_close()
        mind.shutdown()
        mind.server_close()


def test_check_28_buffered_fact_stays_out_of_summary_after_deletion() -> None:
    mem.remember_fact("coffee_preference", "oat milk cortado")
    mem.record_conversation_turn("I drink an oat milk cortado every morning.", "Sounds delicious.", entity="amanda")
    mem.record_conversation_turn("Also let's debug the ferry reload later.", "Deal.", entity="amanda")
    mem.forget_fact("coffee_preference")
    mem.summarize_session_now(entity="amanda")
    ctx = mem.load_context_block(query="cortado", entity="amanda")
    assert "cortado" not in ctx.lower()
    assert "oat milk" not in ctx.lower()


def test_check_29_removed_episode_stays_removed_on_next_save() -> None:
    res = mem.save_episode(
        session_id="ep-tombstone-1",
        entity="amanda",
        summary="Original deleted session about Baxter and ferry.",
        turn_count=3,
    )
    eid = res["id"]
    mem.delete_episode(eid)
    mem.save_episode(
        session_id="ep-tombstone-1",
        entity="amanda",
        summary="Revived text that should never appear.",
        turn_count=4,
    )
    assert mem.list_episodes(entity="amanda") == []


def test_check_30_one_day_retention_omits_old_fact_and_episode() -> None:
    mem.remember_fact("old_fact", "stale secret 1999")
    mem.save_episode(
        session_id="ep-old-1",
        entity="amanda",
        summary="Old call from five days ago.",
        turn_count=2,
    )
    old_ts = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat(timespec="seconds")
    conn = sqlite3.connect(str(mem.default_memory_db_path()))
    conn.execute("UPDATE facts SET created_at = ?, updated_at = ?, last_accessed_at = ? WHERE key = 'old_fact'", (old_ts, old_ts, old_ts))
    conn.execute("UPDATE episodes SET started_at = ?, ended_at = ? WHERE session_id = 'ep-old-1'", (old_ts, old_ts))
    conn.commit()
    conn.close()

    mem.update_memory_settings(retention_days=1)
    assert "old_fact" not in mem.load_memory(entity="amanda")
    assert mem.search_memory("stale", entity="amanda")["count"] == 0
    assert mem.list_episodes(entity="amanda") == []


def test_check_31_explicit_distinct_session_ids_retain_two_episodes() -> None:
    mem.save_episode(session_id="one", entity="amanda", summary="Call one summary.", turn_count=2)
    mem.save_episode(session_id="two", entity="amanda", summary="Call two summary.", turn_count=2)
    ids = [e["session_id"] for e in mem.list_episodes(entity="amanda")]
    assert "one" in ids and "two" in ids


def test_check_32_going_private_before_inflight_summary_returns_prevents_write() -> None:
    started = threading.Event()
    release = threading.Event()

    class _SlowSummaryHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            started.set()
            release.wait(timeout=3.0)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            body = {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({
                                "summary": "Should not commit after privacy.",
                                "open_loops": "",
                                "topics": "privacy",
                            })
                        }
                    }
                ]
            }
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *_args) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowSummaryHandler)
    ht = threading.Thread(target=httpd.serve_forever, daemon=True)
    ht.start()
    try:
        sid = "inflight-priv-sess"
        mem.record_conversation_turn("Secret turn 1.", "Ok.", session_id=sid, entity="amanda")
        mem.record_conversation_turn("Secret turn 2.", "Ok.", session_id=sid, entity="amanda")
        out: dict = {}

        def _run() -> None:
            out["res"] = mem.summarize_session_now(
                session_id=sid,
                entity="amanda",
                mind_url=f"http://127.0.0.1:{httpd.server_address[1]}/v1",
                model="fake",
            )

        wt = threading.Thread(target=_run, daemon=True)
        wt.start()
        assert started.wait(timeout=2.0)
        mem.set_session_private(True, session_id=sid)
        release.set()
        wt.join(timeout=3.0)
        assert mem.list_episodes(entity="amanda") == []
    finally:
        httpd.shutdown()
        httpd.server_close()


_DEFAULT_SEEDED_CALLS = [
    {
        "prompts": [
            "Hey, how's your day going?",
            "I'm building a game called Midnight Harbor.",
            "Every time I fix the reflections, the whole sea starts to flicker.",
            "My dog's name is Baxter.",
            "I prefer coffee with a little cream, no sugar.",
            "Remember that I'm hoping to finish the first playable version on Friday.",
            "Anyway, catch up later.",
        ]
    },
    {
        "prompts": [
            "I finally got those reflections working!",
            "Unfortunately I found another bug: the ferry disappears when I reload.",
            "Actually, I've moved the deadline to Monday. Remember that instead.",
            "Going to take a break until tomorrow.",
        ]
    },
]


def test_seeded_three_call_continuity_prompts_json() -> None:
    prompts_path = Path("/Users/ian/Movies/Amanda-Gemini-Handoff/Evidence/Prompts.json")
    if not prompts_path.is_file():
        prompts_path = Path(__file__).resolve().parent / "_prompts_seed.json"
    calls = json.loads(prompts_path.read_text(encoding="utf-8")) if prompts_path.is_file() else _DEFAULT_SEEDED_CALLS
    mem.set_active_entity("amanda")

    # Call 1: Midnight Harbor, Baxter, coffee, Friday deadline
    mem.start_new_session("amanda")
    for p in calls[0]["prompts"]:
        mem.record_conversation_turn(p, "Noted.", entity="amanda")
        mem.maybe_auto_remember_turn(p)
        if p.startswith("Remember that I'm hoping to finish"):
            mem.remember_fact("playable_deadline", "Friday", category="project", scope="shared")
        if "Midnight Harbor" in p:
            mem.remember_fact("current_game", "Midnight Harbor", category="project", scope="shared")
    mem.summarize_session_now(entity="amanda")

    # Call 2: Deadline correction Friday -> Monday + ferry reload bug
    mem.start_new_session("amanda")
    for p in calls[1]["prompts"]:
        mem.record_conversation_turn(p, "Noted.", entity="amanda")
        mem.maybe_auto_remember_turn(p)
        if "moved the deadline to Monday" in p:
            mem.remember_fact("playable_deadline", "Monday", category="project", scope="shared")
    mem.summarize_session_now(entity="amanda")

    # Call 3: Recall + Forget coffee + Verify Call 4 doesn't revive coffee
    mem.start_new_session("amanda")
    eps = mem.list_episodes(entity="amanda")
    assert len(eps) == 2
    ctx3 = mem.load_context_block(query="Midnight Harbor Baxter coffee Friday Monday ferry", entity="amanda")
    assert "Midnight Harbor" in ctx3
    assert "Baxter" in ctx3
    assert "Monday" in ctx3
    assert "ferry" in ctx3.lower()

    # Forget coffee in Call 3 -> Call 4 fresh check sees NO coffee anywhere in facts or past conversations
    mem.forget_fact("coffee")
    ctx4 = mem.load_context_block(query="How do I take my coffee?", entity="amanda")
    assert "little cream" not in ctx4.lower()
    assert not any("coffee" in k.lower() for k in mem.load_memory(entity="amanda"))
