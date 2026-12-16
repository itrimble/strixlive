# SPDX-License-Identifier: Apache-2.0
"""The written plan and the vendored SparkLive pin stay in the tree."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_research_recommends_hybrid_and_records_moat():
    text = (ROOT / "RESEARCH.md").read_text()
    assert "Hybrid (c)" in text
    assert "https://github.com/AMD-Ecosystem/moat" in text
    assert "gfx1151" in text
    assert "OpenRAIL-M" in text


def test_plan_and_strix_checks_exist():
    plan = (ROOT / "PORT_PLAN.md").read_text()
    checks = (ROOT / "STRIX_TEST.md").read_text()
    assert "960 ms" in plan
    assert "amd_verified" in checks
    assert "HSA_OVERRIDE_GFX_VERSION" in checks


def test_vendored_sparklive_keeps_the_apache_notice():
    vendor = (ROOT / "third_party/sparklive/VENDOR.md").read_text()
    license_text = (ROOT / "third_party/sparklive/LICENSE").read_text()
    assert "d31b9269f606062ad4ede11b77c57d068ff067bc" in vendor
    assert "Apache License" in license_text
    gateway = (ROOT / "third_party/sparklive/gateway/webrtc_gateway.py").read_text()
    assert "SPDX-License-Identifier: Apache-2.0" in gateway


def test_rocm_compose_does_not_pretend_a_model_is_loaded():
    dockerfile = (ROOT / "deploy/Dockerfile.rocm").read_text()
    compose = (ROOT / "deploy/docker-compose.yml").read_text()
    assert "gfx1151" in dockerfile or "rocm10.2.0" in dockerfile
    assert "HSA_OVERRIDE_GFX_VERSION" in compose
    assert "HSA_OVERRIDE_GFX_VERSION:-}" in compose or 'HSA_OVERRIDE_GFX_VERSION: ${HSA_OVERRIDE_GFX_VERSION:-}' in compose
    assert "--backend rocm" in dockerfile or "--backend\", \"rocm\"" in dockerfile
