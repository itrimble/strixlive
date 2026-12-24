# SPDX-License-Identifier: Apache-2.0
"""Pytest fixtures isolating mutable user cache/memory/index/MCP paths from live host state."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import pytest


@pytest.fixture(autouse=True)
def _cool_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not wait for the real GPU, which may be busy with someone else's job."""
    from halolive.eval.dojo import safety

    monkeypatch.setattr(safety, "gpu_temp_c", lambda: 40.0)


@pytest.fixture(autouse=True)
def _isolate_user_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(tmp_path / "sparklive_assets"))
    monkeypatch.setenv("HALOLIVE_MEMORY_PATH", str(tmp_path / "memory.json"))
    monkeypatch.setenv("HALOLIVE_MEMORY_DB", str(tmp_path / "memory.sqlite"))
    monkeypatch.setenv("HALOLIVE_PROJECTS_INDEX_PATH", str(tmp_path / "projects_fts.sqlite"))
    monkeypatch.setenv("HALOLIVE_MCP_CONFIG", str(tmp_path / "mcp.json"))
    if "halolive.mind.mcp" in sys.modules:
        sys.modules["halolive.mind.mcp"].reset_mcp_manager(tmp_path / "mcp.json")
    yield
    if "halolive.mind.mcp" in sys.modules:
        sys.modules["halolive.mind.mcp"].reset_mcp_manager(tmp_path / "mcp.json")
