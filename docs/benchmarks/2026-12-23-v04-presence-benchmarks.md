# StrixLive v0.4 — 7-Pillar Realtime Presence & Duplex Benchmarks (`strix1`)

- **Date:** 2026-12-23
- **Host:** `strix1` — AMD Ryzen AI Max+ 395 (Strix Halo, Radeon 8060S `gfx1151`, 124 GiB unified memory, XDNA2 NPU)
- **Active Stack:** `Qwen3.5-35B-A3B` (`halogen-18102`) + `AvatarForcing` (`NFE=8 bf16`, `25 fps`) + `Chatterbox Turbo 350M` (`Amanda`) + XDNA2 NPU sidecar (`flm serve qwen3.5:2b + whisper-v3:turbo`)
- **Raw JSON:** [2026-12-23-v04-presence-benchmarks.json](2026-12-23-v04-presence-benchmarks.json)
- **Runner:** [scripts/benchmark_v04_presence.py](../../scripts/benchmark_v04_presence.py)

## 7-Pillar Hardware Verification Summary (7 / 7 PASS)

| Pillar | Capability | Compute Target | Live Measurement on `strix1` |
|---|---|---|---|
| **1** | **AvatarForcing Native Reactive Listening** (`user_wa` + `user_motion`) | Radeon 8060S (2-branch CFG, `0 GB` extra VRAM) | **`64.61 FPS`** (`154.8 ms` / 10-frame block; `flow 33.6 ms`, `decode 118.7 ms`, `est_fps 61.6` end-to-end with user camera motion) |
| **2** | **Pipecat Smart Turn v3.2** (`smart-turn-v3.2-cpu.onnx`, ~8 MB INT8) | Zen 5 CPU (`4` threads, `0%` GPU) | **`19.17 ms` median** (`18.15–26.08 ms`); complete mean prob **`0.9901`** vs mid-sentence cut probs **`0.0199` / `0.0206`**; `0.0000` MAE vs HuggingFace `WhisperFeatureExtractor` |
| **3** | **Chatterbox Turbo True Token-Chunk Streaming** (`Amanda` voice cloning) | Radeon 8060S (`16`-token first chunk + `28`-token stream, 2-step S3Gen) | **`389.6 ms` median TTFA (`294.9 ms` warm)** vs `3,176.6 ms` non-streaming = **`8.15× faster`** (`-2,787.0 ms` saved); `8` crossfaded chunks, `7.475 s` audio at **`0.518 RTF`** + instant mid-stream barge-in |
| **4** | **Continuous Visual Presence, Gaze & Affect + NPU Ambient Glance** | Zen 5 CPU (`MediaPipe FaceLandmarker` 3.6 MB XNNPACK) + XDNA2 NPU (`qwen3.5:2b`) | **`11.83 ms` median CPU** (`11.35 ms` min, `0%` iGPU), `478` landmarks + `52` ARKit blendshapes (`smile: 0.534`, `yaw: -2.0°`, `pitch: 11.0°`) + live event-triggered NPU ambient scene cache |
| **5** | **CPU Acoustic Prosody + Active Backchanneling + Studio Audio Polish** | Zen 5 CPU (`0%` GPU) | **`2.43 ms` median CPU** prosody classification (`excited` → `mood="excited"`), non-interrupting listening nods on long incomplete pauses, soft-knee RMS leveling (`0.0283` → `0.0566`) + `-54 dBFS` room-tone continuity |
| **6** | **Client-Side WebGL CAS Sharpening & Living Ambient Studio Backdrop** | Browser WebGL (`0%` server GPU) | Live at `:8790` (`initVisualEnhance`, `#strixEnhanceCanvas` 5-tap FidelityFX-style CAS shader, time-of-day backdrop, 10 persisted Settings toggles) |
| **7** | **Optional Full-Duplex Hangout / Omni Router + 3DGS Bridge** | Cascade / Hangout / Omni + `VideoBlockRunner` bridge | Live `cascade ↔ hangout ↔ omni` switching + `GET /v1/video/backends` exposing `avatarforcing`, `flashhead_lite`, and `gs3d_bridge` |

## Unit, Contract & Regression Verification

- `pytest -q` on `strix1`: **190 passed, 0 failed** (`36.35 s`), including `tests/test_presence_v04.py` (all 7 pillars + HTTP API) and `tests/test_repo_contract.py` (`third_party/sparklive/` untouched).
- `node --check` on assembled 8-module UI bundle (`01_pip_av_prefs.js` through `08_visual_enhance.js`): **0 errors**.
- Live `bench62_v5` regression check on `strix1` post-v0.4: **`105 / 112`** auto (`81/88` core + **`24 / 24` TTS A7–A18**, `0.12 ms` normalizer median, `0` forbidden calls) + **3 / 3 live checks PASS** (`barge_in_stop: 2.3 ms`, `tts_first_audio_baseline: 92.5 ms`, `video_chunk_cadence: 254.5 ms`).
