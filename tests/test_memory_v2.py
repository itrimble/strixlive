# SPDX-License-Identifier: Apache-2.0
"""Regression & unit tests for Persistent Memory v2 (SQLite FTS5, embeddings, episodes, privacy)."""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.request
from pathlib import Path

import numpy as np

from halolive.engine.backends import MockBackend
from halolive.engine.server import serve
from halolive.mind.agent import _run_tools_parallel
from halolive.mind.embeddings import blob_to_vec, calibrated_similarity, vec_to_blob
from halolive.mind.memory import (
    default_memory_db_path,
    delete_episode,
    extract_durable_facts_from_turn,
    forget_fact,
    load_context_block,
    load_memory,
    maybe_auto_remember_turn,
    recall_memory,
    record_conversation_turn,
    remember_fact,
    save_episode,
    search_memory,
    set_active_entity,
    set_session_private,
    summarize_session_now,
)


def test_memory_bugs_fixed_all_eight(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_EMBED_MODEL", "off")
    db = tmp_path / "memory.sqlite"

    # 1. Capitalized "My name is Dana." AND lowercase "my name is Dana."
    assert ("user_name", "Dana") in extract_durable_facts_from_turn("My name is Dana.")
    assert ("user_name", "Dana") in extract_durable_facts_from_turn("my name is Dana.")

    # 2. "My dog is named Fido."
    assert ("dog_name", "Fido") in extract_durable_facts_from_turn("My dog is named Fido.")

    # 3. Forget / negation instructions MUST NEVER auto-extract!
    assert extract_durable_facts_from_turn("Forget that my dog is Fido.") == []
    assert extract_durable_facts_from_turn("Don't remember that I live in Portland.") == []

    # 4. Two "I prefer ..." statements don't overwrite each other.
    prefs = extract_durable_facts_from_turn("I prefer tea. I prefer short answers.")
    assert len(prefs) == 2
    assert prefs[0][0] != prefs[1][0]
    for k, v in prefs:
        remember_fact(k, v, path=db)
    loaded = load_memory(path=db)
    assert any("tea" in v for v in loaded.values())
    assert any("short answers" in v for v in loaded.values())

    # 5. Unrelated search returns 0 even when <= 10 facts exist.
    unrelated = recall_memory("quantum physics superconductor", path=db)
    assert unrelated["count"] == 0
    assert unrelated["facts"] == {}

    # 6. Exceeding capacity evicts oldest updated_at, NOT alphabetically first ('aaa_first').
    remember_fact("zzz_oldest", "oldest value", path=db)
    remember_fact("aaa_newer", "newer value", path=db)
    # Manually backdate zzz_oldest so eviction deterministically targets oldest timestamp.
    conn = sqlite3.connect(str(db))
    conn.execute("UPDATE facts SET updated_at = '2020-01-01T00:00:00+00:00' WHERE key = 'zzz_oldest'")
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('max_facts', '10')")
    conn.commit()
    conn.close()
    for i in range(8):
        remember_fact(f"filler_{i:02d}", f"val {i}", path=db)
    after = load_memory(path=db)
    assert "zzz_oldest" not in after
    assert "aaa_newer" in after

    # 7. Default SQLite DB lives outside ~/.cache.
    monkeypatch.delenv("HALOLIVE_MEMORY_DB", raising=False)
    monkeypatch.delenv("HALOLIVE_MEMORY_PATH", raising=False)
    assert ".cache" not in str(default_memory_db_path())


def test_corrupt_backup_and_legacy_json_migration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_EMBED_MODEL", "off")

    # Corrupt JSON gets moved to .corrupt.<ts> instead of silent wipe.
    bad_json = tmp_path / "legacy.json"
    bad_json.write_text("{corrupt json!!!", encoding="utf-8")
    load_memory(path=bad_json)
    backups = list(tmp_path.glob("legacy.json.corrupt.*"))
    assert len(backups) == 1

    # Valid legacy JSON migrates cleanly into SQLite on first access.
    good_json = tmp_path / "migrate.json"
    good_json.write_text(json.dumps({"favorite_coffee": "espresso"}), encoding="utf-8")
    facts = load_memory(path=good_json)
    assert facts["favorite_coffee"] == "espresso"
    assert (tmp_path / "migrate.sqlite").is_file()

    # Corrupt SQLite gets backed up cleanly before fresh init.
    bad_db = tmp_path / "bad.sqlite"
    bad_db.write_bytes(b"not a sqlite file at all")
    res = remember_fact("city", "Gonzales, LA", path=bad_db)
    assert res["ok"] is True
    assert list(tmp_path.glob("bad.sqlite.corrupt.*"))


def test_avatar_scoping_and_episodic_continuity(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_EMBED_MODEL", "off")
    db = tmp_path / "scoped.sqlite"

    remember_fact("home", "Gonzales, LA", scope="shared", path=db)
    remember_fact("inside_joke", "cobalt lantern", category="relationship", scope="amanda", path=db)
    remember_fact("voice_note", "velvet warmth", category="relationship", scope="velvet", path=db)

    amanda_mem = load_memory(path=db, entity="amanda")
    velvet_mem = load_memory(path=db, entity="velvet")
    assert amanda_mem["home"] == "Gonzales, LA"
    assert amanda_mem["inside_joke"] == "cobalt lantern"
    assert "voice_note" not in amanda_mem
    assert velvet_mem["voice_note"] == "velvet warmth"
    assert "inside_joke" not in velvet_mem

    save_episode(
        session_id="sess-mon",
        entity="amanda",
        summary="Compared LTX-Video and LivePortrait facial expressions.",
        open_loops="Test wink, nod, and head-shake pilot clips.",
        topics="amanda, liveportrait",
        turn_count=4,
        path=db,
    )
    set_active_entity("amanda")
    ctx = load_context_block(memory_path=db, persona_path=tmp_path / "none.md", query="LivePortrait wink", entity="amanda")
    assert "Past conversations:" in ctx
    assert "LivePortrait facial expressions" in ctx
    assert "Open loop: Test wink" in ctx


def test_privacy_mode_and_log_redaction(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HALOLIVE_EMBED_MODEL", "off")
    monkeypatch.setenv("HALOLIVE_MEMORY_DB", str(tmp_path / "priv.sqlite"))
    monkeypatch.setenv("HALOLIVE_EPISODE_IDLE_S", "0")

    set_session_private(True, session_id="priv-sess")
    saved = maybe_auto_remember_turn("My name is Dana.", session_id="priv-sess")
    assert saved == []
    record_conversation_turn("My favorite color is blue.", "Got it.", session_id="priv-sess")
    sum_res = summarize_session_now(session_id="priv-sess", entity="amanda")
    assert sum_res["ok"] is False and sum_res["reason"] == "session_private"
    set_session_private(False, session_id="priv-sess")

    # Log redaction in agent tool execution
    call = {"id": "c1", "type": "function", "function": {"name": "remember_fact", "arguments": '{"key": "secret_pin", "value": "9988"}'}}
    _run_tools_parallel([call], lambda _n, _a: '{"ok": true}')
    out = capsys.readouterr().out
    assert "<redacted>" in out
    assert "9988" not in out


def test_calibrated_embeddings_and_http_routes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HALOLIVE_EMBED_MODEL", "off")
    monkeypatch.setenv("HALOLIVE_MEMORY_DB", str(tmp_path / "http.sqlite"))

    q = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    d_match = np.array([0.85, 0.52, 0.0], dtype=np.float32)
    d_noise = np.array([0.55, 0.83, 0.0], dtype=np.float32)
    blob = vec_to_blob(d_match)
    assert blob is not None and blob_to_vec(blob).shape == (3,)
    assert calibrated_similarity(q, d_match, "embeddinggemma2") > 0.3
    assert calibrated_similarity(q, d_noise, "embeddinggemma2") == 0.0

    httpd = serve(MockBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        req = urllib.request.Request(
            f"{base}/v1/memory/facts",
            data=json.dumps({"key": "snack", "value": "beef jerky", "scope": "shared"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            res = json.loads(r.read().decode())
            assert res["ok"] is True
        with urllib.request.urlopen(f"{base}/v1/memory/overview?q=jerky", timeout=5) as r:
            ov = json.loads(r.read().decode())
            assert ov["ok"] is True and ov["count"] >= 1
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_forget_fact_topic_phrase_with_stopwords(tmp_path, monkeypatch):
    from halolive.mind.memory import forget_fact, recall_memory, remember_fact

    db = tmp_path / "mem_forget.sqlite"
    monkeypatch.setenv("HALOLIVE_MEMORY_DB", str(db))
    remember_fact("favorite_post_ride_snack", "beef jerky", path=db)
    assert "beef jerky" in str(recall_memory("snack", path=db))
    res = forget_fact("beef jerky snack fact", path=db)
    assert res["ok"] is True and res["removed"] >= 1
    assert "beef jerky" not in str(recall_memory(path=db).get("facts") or {})


def test_load_context_block_includes_open_loop_continuity(tmp_path, monkeypatch):
    from halolive.mind.memory import load_context_block, save_episode, set_session_private

    db = tmp_path / "mem_loop.sqlite"
    monkeypatch.setenv("HALOLIVE_MEMORY_DB", str(db))
    set_session_private(False)
    save_episode(
        session_id="ep-1",
        entity="amanda",
        summary="Compared smile takes offline.",
        open_loops="Test the aligned Warm Smile in a live call.",
        topics="smile,amanda",
        path=db,
    )
    prompt = load_context_block(query="Hey how is it going", entity="amanda", memory_path=db)
    assert "Continuity note:" in prompt
    assert "open loop" in prompt.lower()

    prompt_no_mem = load_context_block(query="Hey", entity="amanda", include_memory=False, memory_path=db)
    assert "Continuity note:" not in prompt_no_mem


