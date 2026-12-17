# SPDX-License-Identifier: Apache-2.0
"""Tests for the 50-prompt StrixLive benchmark suite and deterministic graders."""

from __future__ import annotations


def test_benchmark_50_catalog_completeness():
    from halolive.eval.benchmark_50 import PROMPTS_50, QUICK_IDS

    assert len(PROMPTS_50) == 50
    assert [p.id for p in PROMPTS_50] == list(range(1, 51))
    assert QUICK_IDS == {1, 15, 21, 29, 31, 50}


def test_benchmark_50_deterministic_graders():
    from halolive.eval.benchmark_50 import (
        grade_accuracy_prompt,
        grade_asr_prompt,
        grade_barge_in,
    )

    assert grade_accuracy_prompt(1, "56")[0] == 2
    assert grade_accuracy_prompt(1, "The answer is 56.")[0] == 1
    assert grade_accuracy_prompt(2, "Star Pulse\nOrbit Drift\nNeon Void")[0] == 2
    assert grade_accuracy_prompt(4, "It ends at 3:00.")[0] == 2
    assert grade_accuracy_prompt(4, "It ends at 3:00 EST.")[0] == 1
    assert grade_accuracy_prompt(5, "No, you are 2 GB short.")[0] == 2

    assert grade_asr_prompt(11, "SwiftUI, SpriteKit, WebRTC, DGX Spark, and Glitter", 1)[0] == 2
    assert grade_asr_prompt(12, "B as in Bravo, D as in Delta, six zero eight", 1)[0] == 2
    assert grade_asr_prompt(15, "What is the capital of Alabama?", 1)[0] == 2
    assert grade_asr_prompt(15, "What is the capital of Alabama?", 2)[0] == 1

    assert grade_barge_in(42.0, 0, "Four.", ("4", "four"))[0] == 2
    assert grade_barge_in(42.0, 1, "Five, six, four", ("4", "four"))[0] == 0


def test_benchmark_50_v3_catalog_and_strict_tool_grading():
    from halolive.eval.benchmark_50_v3 import (
        FOCUS_V3_IDS,
        PROMPTS_V3,
        _clean_line_titles,
        grade_v3_constraint,
        grade_v3_tool_case,
        measure_acoustic_silence_gap_s,
    )
    import numpy as np

    assert len(PROMPTS_V3) == 50
    assert [p.id for p in PROMPTS_V3] == list(range(1, 51))
    assert sum(1 for p in PROMPTS_V3 if p.section != "live") == 44
    assert sum(1 for p in PROMPTS_V3 if p.section == "live") == 6
    assert FOCUS_V3_IDS == {31, 32, 33, 37, 45, 46, 47, 48}

    # Forbidden tool calls force score 0 even when text looks right
    assert grade_v3_constraint(2, "birch, amber, Raven", [])[0] == 2
    assert grade_v3_constraint(2, "birch, amber, Raven", [{"name": "web_search"}])[0] == 0
    assert grade_v3_constraint(3, "84", [])[0] == 2
    assert grade_v3_constraint(5, "No, you need 1 GB more.", [])[0] == 2

    assert _clean_line_titles("Timber Sense, Wood Echo, Forest Pulse") == ["Timber Sense", "Wood Echo", "Forest Pulse"]
    assert grade_v3_tool_case(37, "Timber Sense, Wood Echo, Forest Pulse", [])[0] == 2
    assert grade_v3_tool_case(37, "Timber Sense, Wood Echo, Forest Pulse", [{"name": "web_search"}])[0] == 0
    assert grade_v3_tool_case(37, "Pine Log\nCedar Trace", [])[0] == 0
    assert grade_v3_tool_case(37, "Pine Log\nCedar Trace\nBirch Watch", [])[0] == 2
    assert grade_v3_tool_case(37, "Pine Log\nCedar Trace\nBirch Watch", [{"name": "web_search"}])[0] == 0
    assert grade_v3_tool_case(36, "Diagnostics are unavailable.", [{"name": "check_session_diagnostics"}])[0] == 2
    assert grade_v3_tool_case(36, "Diagnostics are unavailable.", [{"name": "check_session_diagnostics"}, {"name": "check_session_diagnostics"}])[0] == 0

    sig = np.concatenate([
        np.ones(1600, dtype=np.float32) * 0.2,
        np.zeros(32000, dtype=np.float32),
        np.ones(1600, dtype=np.float32) * 0.2,
    ])
    assert measure_acoustic_silence_gap_s(sig, 16000) == 2.0


def test_benchmark_50_v4_catalog_completeness():
    from halolive.eval.benchmark_50_v4 import PROMPTS_V4

    assert len(PROMPTS_V4) == 50
    assert [p.id for p in PROMPTS_V4] == list(range(1, 51))
    sections = {}
    for p in PROMPTS_V4:
        sections[p.section] = sections.get(p.section, 0) + 1
    assert len(sections) == 5
    assert all(cnt == 10 for cnt in sections.values())
