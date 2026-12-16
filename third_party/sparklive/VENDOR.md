# Vendored SparkLive

Unmodified copy of [Enntity/sparklive](https://github.com/Enntity/sparklive) **v0.4.1**, commit `d31b9269f606062ad4ede11b77c57d068ff067bc` (2026-12-13).

- License: Apache-2.0. Copyright 2026 Enntity Labs. See `LICENSE` and the `SPDX-License-Identifier: Apache-2.0` headers in the source.
- This tree is the hardware-agnostic Python and JavaScript layer: gateway, voice-call bridge, studio, web UI, and SDKs. It talks to an engine over HTTP (`--glitter-url`, default port 8791).
- Removed from this copy: the `.git` directory, `docs/assets/banner.gif`, and `docs/assets/social-preview.jpg`. No other files were edited.
- `tools/export_trt_engines.py`, `deploy/Dockerfile.glitter`, and `deploy/docker-compose.yml` are NVIDIA DGX Spark (TensorRT 10.13, CUDA SM121) references. They are not the AMD path.
- The engine they call, [Enntity/glitter](https://github.com/Enntity/glitter) commit `be4626072af57e5a4ba064aa7eb0d1728931f613` (2026-12-13, `main`, ahead of tag v0.3.0), is **not** vendored. It is C++/CUDA for GB10 / SM121.

Halo Live replaces that engine. See `halolive/engine/` and `PORT_PLAN.md`.
