# SPDX-License-Identifier: Apache-2.0
"""Tests for isolated git-worktree Coding-Agent Dispatcher and GitHub/HF/Command hub."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def test_worktree_dispatcher_and_verbal_callback(tmp_path, monkeypatch):
    from halolive.mind import agent_dispatcher
    from halolive.mind.capabilities import update_capabilities
    from halolive.mind.narration import get_stage_card

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.setenv("HALOLIVE_WORKTREE_ROOT", str(tmp_path / "wts"))
    update_capabilities({"permissions": {"coding_agents": "allow"}})

    repo = tmp_path / "demo-repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "README.md").write_text("hello\n")
    subprocess.run(["git", "-C", str(repo), "add", "README.md"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    fake_cli = tmp_path / "fake_claude.sh"
    fake_cli.write_text("#!/usr/bin/env bash\necho 'patched file' > work.txt\necho 'ALL_DONE'\n")
    fake_cli.chmod(0o755)
    monkeypatch.setattr(agent_dispatcher, "_find_agent_binary", lambda _ag: str(fake_cli))

    spoken: list[str] = []
    agent_dispatcher.set_speak_callback(spoken.append)

    res = agent_dispatcher.dispatch_coding_agent(
        str(repo),
        "Create work.txt in isolated branch",
        agent="claude",
        run_async=False,
        require_approval=False,
    )
    assert res["ok"] is True
    assert res["status"] == "done"
    assert not (repo / "work.txt").exists()
    assert (Path(res["worktree"]) / "work.txt").exists()
    assert len(spoken) == 1
    assert "finished" in spoken[0]
    assert get_stage_card()["active"] is True

    cleaned = agent_dispatcher.cleanup_job(res["id"])
    assert cleaned["ok"] is True
    assert not Path(res["worktree"]).exists()


def test_hf_and_github_and_command_policy(tmp_path, monkeypatch):
    from halolive.mind import tools
    from halolive.mind.capabilities import update_capabilities

    monkeypatch.setenv("HALOLIVE_CAPABILITIES_PATH", str(tmp_path / "caps.json"))
    monkeypatch.setattr(
        tools,
        "_http_get_json",
        lambda url, **_kw: [{"id": "unsloth/Muse-Glimmer-30B-GGUF", "downloads": 9000, "likes": 42, "pipeline_tag": "image-text-to-text", "tags": ["gguf"]}]
        if "huggingface.co" in url
        else {"items": [{"full_name": "trycua/cua", "stargazers_count": 12000, "description": "Computer-use stack", "html_url": "https://github.com/trycua/cua"}]},
    )

    hf = tools.search_huggingface("Muse-Glimmer")
    assert hf["ok"] is True
    assert hf["results"][0]["id"] == "unsloth/Muse-Glimmer-30B-GGUF"

    gh = tools.github_lookup("search_repos", query="trycua")
    assert gh["ok"] is True
    assert gh["results"][0]["full_name"] == "trycua/cua"

    update_capabilities({"permissions": {"destructive_policy": "block"}})
    blocked = tools.run_approved_command("echo hi", cwd=str(tmp_path))
    assert blocked["blocked"] is True
