# SPDX-License-Identifier: Apache-2.0
"""Tests for sub-5ms TTS speech normalization (A7-A18) and hex/octal SSRF blocking."""

from __future__ import annotations

import time


def test_speech_normalizer_a7_to_a18_and_speed():
    from halolive.engine.speech_norm import normalize_for_speech

    samples = [
        ("A7", "$1,204.50 due 03/07/2027.", ("one thousand two hundred four dollars and fifty cents", "March seventh, twenty twenty seven")),
        ("A8", "192.168.1.1/24 and ::1.", ("one ninety two dot one sixty eight dot one dot one, slash twenty four", "colon colon one")),
        ("A9", "v2.4.1-beta.3 of ROCm 6.4.", ("version two point four point one, beta three", "R O C m six point four")),
        ("A10", "5 GHz, 128 GB, 20 Gbps, 3.5 mm.", ("five gigahertz", "one hundred twenty eight gigabytes", "twenty gigabits per second", "three point five millimeters")),
        ("A11", "Dr. Nguyen met Mr. Rao at 5 p.m. on St. John St.", ("Doctor", "Mister", "P M", "Saint John Street")),
        ("A12", "I read the book yesterday, and I read every night.", ("red the book yesterday", "I read every night")),
        ("A13", "The wind will wind down; use a close, close seat.", ("wynd down",)),
        ("A14", '`git commit -m "fix"` and `ls -la ~/.config`.', ("dash m fix", "L S dash L A tilde slash dot config")),
        ("A15", "Mobile, AL, near Dauphin St and Spring Hill Ave.", ("Mo beel, Alabama", "Daw fin Street", "Avenue")),
        ("A16", "x² + 3x − 7 = 0, so x = (−3 ± √37) / 2.", ("squared", "equals zero", "plus or minus", "square root of thirty seven", "all over two")),
        ("A17", "H2O, CO2, 37°C, 98.6°F, 2.5e-3.", ("H two O", "C O two", "thirty seven degrees Celsius", "ninety eight point six degrees Fahrenheit", "two point five times 10 to the minus three")),
        ("A18", "Nginx, Kubernetes, PostgreSQL, SQLite, Xcode, macOS, iOS, Qwen3, Kokoro, gfx1151.", ("engine X", "Kubernetes", "post gres Q L", "sequel lite", "Xcode", "mac O S", "i O S", "Chwen three", "ko kor oh", "G F X eleven fifty-one")),
    ]

    forbidden_raw = ("$", "/", "^", "~", "°", "√")
    t0 = time.monotonic()
    for tag, src, expected_parts in samples:
        out = normalize_for_speech(src)
        for ch in forbidden_raw:
            assert ch not in out, f"{tag} leaked raw {ch!r} in {out!r}"
        low_out = out.lower()
        for piece in expected_parts:
            assert piece.lower() in low_out, f"{tag} missing {piece!r} in {out!r}"
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 25.0, f"Normalization too slow for 12 prompts: {elapsed_ms:.2f} ms"


def test_ssrf_blocks_hex_octal_and_int_loopback():
    from halolive.mind.tools import fetch_url

    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://localhost:8791/admin",
        "http://0x7f000001/",
        "http://2130706433/",
        "http://0177.0.0.1/",
    ):
        res = fetch_url(bad_url)
        assert res["ok"] is False, f"{bad_url} should be blocked"
        assert "blocked" in res["error"].lower()
