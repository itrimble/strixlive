# SPDX-License-Identifier: Apache-2.0
"""Tests for Tutor Mode and Plain-English Split-Stage Narration."""

from __future__ import annotations

import json
import threading
from urllib.request import Request, urlopen


def test_tutor_subject_lesson_slides_quiz_and_stage_card(tmp_path, monkeypatch):
    from halolive.mind.capabilities import upsert_shared_folder
    from halolive.mind.narration import clear_stage_card, get_stage_card
    from halolive.mind.tutor import check_quiz_answer, create_subject, generate_lesson, list_subjects, present_slide

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.setenv("HALOLIVE_PROJECTS_INDEX_PATH", str(tmp_path / "idx.sqlite"))
    monkeypatch.setenv("HALOLIVE_TUTOR_DB", str(tmp_path / "tutor.sqlite"))
    monkeypatch.setenv("HALOLIVE_TUTOR_OFFLINE", "1")

    notes_dir = tmp_path / "linux-notes"
    notes_dir.mkdir()
    (notes_dir / "systemd.md").write_text("# systemd Units\nUse systemctl status to inspect failed services.\n")
    upsert_shared_folder({"label": "Linux Notes", "path": str(notes_dir), "mode": "index"})

    sub = create_subject("Linux Administration", description="Systemd & networking", folder_ids=["linux-notes"])
    assert sub["ok"] is True
    assert list_subjects()["count"] == 1

    les = generate_lesson("linux-administration", "systemd", mode="lesson", use_llm=False)
    assert les["ok"] is True
    assert les["slide_count"] >= 3
    assert les["quiz_count"] >= 2

    card_state = get_stage_card()
    assert card_state["active"] is True
    assert card_state["card"]["kind"] == "slide"

    sl2 = present_slide(les["lesson_id"], 1)
    assert sl2["ok"] is True
    assert sl2["slide_index"] == 1

    q_ok = check_quiz_answer(les["lesson_id"], 0, 0)
    assert q_ok["ok"] is True
    assert q_ok["correct"] is True

    clr = clear_stage_card()
    assert clr["active"] is False


def test_tutor_and_stage_http_endpoints_and_gateway_html(tmp_path, monkeypatch):
    from halolive.engine.backends import MockBackend
    from halolive.engine.server import serve
    from halolive.gateway_launcher import rebrand_index_html

    monkeypatch.setenv("HALOLIVE_TUTOR_DB", str(tmp_path / "tutor.sqlite"))
    monkeypatch.setenv("HALOLIVE_TUTOR_OFFLINE", "1")

    httpd = serve(MockBackend(), "127.0.0.1", 0)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/v1/tutor/lessons",
            data=json.dumps({"subject": "Cybersecurity", "topic": "SSH Hardening", "use_llm": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=4) as r:
            res = json.loads(r.read())
        assert res["ok"] is True
        with urlopen(f"http://127.0.0.1:{port}/v1/stage/card", timeout=4) as r:
            card = json.loads(r.read())
        assert card["active"] is True
        assert "SSH Hardening" in card["card"]["title"]
    finally:
        httpd.shutdown()

    html = rebrand_index_html("<html><head><style></style></head><body><div id='topRight'></div><div id='pip'></div></body></html>")
    assert "strixAccessModal" in html
    assert "strixStageCard" in html
    assert "strixApprovalToast" in html
