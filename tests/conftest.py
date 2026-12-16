# SPDX-License-Identifier: Apache-2.0
"""Pytest fixtures isolating mutable user cache/memory/index paths from live host state."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPARKLIVE_ASSETS_DIR", str(tmp_path / "sparklive_assets"))
    monkeypatch.setenv("HALOLIVE_MEMORY_PATH", str(tmp_path / "memory.json"))
    monkeypatch.setenv("HALOLIVE_PROJECTS_INDEX_PATH", str(tmp_path / "projects_fts.sqlite"))
