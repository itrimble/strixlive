# SPDX-License-Identifier: Apache-2.0
"""Tests for VBD Voice / Handy bridge."""

from __future__ import annotations


def test_vbd_bridge_toggle_and_dictation(tmp_path, monkeypatch):
    from halolive.mind.capabilities import update_capabilities
    from halolive.mind.vbd_bridge import ingest_dictation, poll_dictations, set_vbd_speak_callback, vbd_status

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    vs_dir = tmp_path / ".voice-stack"
    vs_dir.mkdir()
    (vs_dir / "config.toml").write_text("[voice]\nvoice='af_heart'\n")
    monkeypatch.setenv("HALOLIVE_VOICE_STACK_DIR", str(vs_dir))

    # Disabled by default -> clean error
    denied = ingest_dictation("open cyber lesson")
    assert denied["ok"] is False

    update_capabilities({"narration": {"vbd_voice_bridge": True}})
    st = vbd_status()
    assert st["enabled"] is True
    assert st["voice_stack_configured"] is True

    spoken: list[str] = []
    set_vbd_speak_callback(spoken.append)
    ok = ingest_dictation("launch claude on halolive", auto_send=True, speak_reply="On it.")
    assert ok["ok"] is True
    assert spoken == ["On it."]

    q = poll_dictations(clear=True)
    assert q["count"] == 1
    assert q["items"][0]["text"] == "launch claude on halolive"
    assert poll_dictations()["count"] == 0
