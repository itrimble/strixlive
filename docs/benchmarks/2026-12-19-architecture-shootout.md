# StrixLive Architecture & Model Shootout — Dec 19, 2026

> Measured locally on AMD Strix Halo (`gfx1151`, Radeon 8060S, ROCm 10.2) across `strix1` and `strix2`.  
> Automated benchmark harness and unit-test verification; `amd_verified` remains `false`.

## 1. Video Renderer Shootout (`strix2`, 512x512, 100 frames)

Reproducible harness: [`halolive/eval/benchmark_video_shootout.py`](../../halolive/eval/benchmark_video_shootout.py) using a synthetic 512x512 rockfrontman portrait and 16 kHz audio clip.

| Renderer / Config | Init / Prime | Flow / Batch Median | Decode Median | Chunk / Step Total | Sustained FPS | ms / Frame | Peak Alloc VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AvatarForcing `nfe12_fp32_fast` (current default)** | 4,156.7 ms | 87.3 ms | 107.7 ms | 203.4 ms | **49.16 FPS** | 20.34 ms | 2.134 GB |
| AvatarForcing `nfe8_fp32_fast` | 1,444.5 ms | 56.3 ms | 107.0 ms | 171.5 ms | **58.30 FPS** | 17.15 ms | 2.483 GB |
| AvatarForcing `nfe6_fp32_fast` | 1,535.6 ms | 40.5 ms | 107.6 ms | 156.8 ms | **63.78 FPS** | 15.68 ms | 2.833 GB |
| AvatarForcing `nfe12_bf16_fast` | 1,530.4 ms | 74.2 ms | 108.1 ms | 190.8 ms | **52.42 FPS** | 19.08 ms | 3.191 GB |
| AvatarForcing `nfe10_bf16_fast` | 1,531.8 ms | 66.7 ms | 108.9 ms | 183.8 ms | **54.39 FPS** | 18.38 ms | 2.484 GB |
| **AvatarForcing `nfe8_bf16_fast` (recommended candidate)** | 1,667.7 ms | 48.1 ms | 107.3 ms | 163.9 ms | **61.01 FPS** | 16.39 ms | **2.128 GB** |
| MuseTalk v1.5 `fp16_bs8` | 5,140.5 ms | 256.7 ms | — | 256.7 ms | 31.17 FPS | 32.08 ms | 3.256 GB |
| MuseTalk v1.5 `fp16_bs1` | 3,791.3 ms | 41.9 ms | — | 41.9 ms | 23.85 FPS | 41.94 ms | 2.606 GB |

### Visual & Architectural Findings
- **AvatarForcing beats MuseTalk v1.5 on both speed and frame naturalness**: AvatarForcing renders the full 512x512 portrait with head motion, blinks, and expression dynamics at **49.2–63.8 FPS** (~2.13 GB VRAM), whereas MuseTalk v1.5 (`23.9–31.2 FPS`, `2.61–3.26 GB` VRAM) only inpaints a 256x256 lower-face crop over static frames, leaving a softer mouth interior relative to surrounding pixels and zero natural head movement.
- **`nfe8_bf16_fast` vs `nfe12_fp32_fast`**: Dropping NFE from 12 to 8 with `bf16` flow cuts chunk compute from **203.4 ms** to **163.9 ms** (**+24.1% FPS**: 49.16 -> 61.01 FPS) at equal peak VRAM (`2.128 GB` vs `2.134 GB`). Live activation (`HALOLIVE_AF_NFE=8`) is staged pending user sign-off.

---

## 2. TTS Backend & ROCm Tuning Shootout (`strix1`, 3 fixed sentences)

Private blind WAVs for subjective listening (stored strictly outside this repository at `/Users/ian/Movies/Amanda-Voice-Shootout-20261219/Voice_A.wav`–`Voice_E.wav`):

| Blind Sample | Backend & Mode | Warmup / Ready | Median Latency | Median RTF | Notes |
|---|---|---:|---:|---:|---|
| `Voice_E.wav` | **Kokoro-82M** (`af_heart:0.65+af_bella:0.35` @ 0.93x) | 6,996.8 ms | **161.3 ms** | **0.032x** | Non-cloning baseline; ultra-low latency |
| `Voice_A.wav` | **Chatterbox Turbo 350M** (`voice_ref.wav`, 5.12s) | 13,470.8 ms | **2,062.4 ms** | **0.561x** | Active default; faster than real time (`<0.6x`), supports `[laugh]` / `[chuckle]` cues |
| `Voice_C.wav` | Qwen3-TTS-12Hz-0.6B-Base (`voice_ref.wav` xvec, `ROCBLAS_USE_HIPBLASLT=0`) | 5,964.3 ms | 3,518.0 ms | 0.939x | Speaker-embedding-only clone mode |
| `Voice_B.wav` | Qwen3-TTS-12Hz-0.6B-Base (`voice_ref.wav` ICL, `ROCBLAS_USE_HIPBLASLT=0`) | 7,455.8 ms | 4,337.6 ms | 0.936x | **14.4% faster** than `HIPBLASLT=1` (5,066.0 ms / 1.334x RTF) |
| `Voice_D.wav` | Qwen3-TTS-12Hz-0.6B-Base (`expressive.wav` ICL, `ROCBLAS_USE_HIPBLASLT=0`) | 5,989.1 ms | 5,963.8 ms | 1.438x | Quicker/expressive reference clip |

### Applied ROCm Optimization
- `halolive/engine/qwen3_voice.py` now enforces `ROCBLAS_USE_HIPBLASLT=0` (overridable via `HALOLIVE_QWEN3_HIPBLASLT`) on the persistent Qwen3 worker subprocess so `bin/run-strix.sh`'s global `ROCBLAS_USE_HIPBLASLT=1` does not regress Qwen3-TTS by ~14%.

---

## 3. Amanda Natural Smile & Voice Reference Status (`strix1`)

- Active `voice_ref.wav` at `~/.config/halolive/entities/amanda/voice_ref.wav` matches the cleaned 5.12 s reference (`IMG_5330/5331`).
- Rebuilt smile verification (`Integration/smile.py check`): `Current aligned · Available lp_v1, phone-aligned, phone-listening, phone-natural, phone-portrait, phone-quiet-aligned`.
- `POST /v1/live/direct {"gesture":"smile"}` returns `{"ok": true, "entity": "amanda", "gesture": "smile", "status": "skipped", "playing": false, "pose_matched": true, "frames": 0, "amd_verified": false}` (expected when idle loop is not actively streaming to a WebRTC peer).

---

## 4. `bench62_v5` Quality & Speech Normalization Improvements (`strix1`)

| Metric | Before Baseline | After Fixes | Delta |
|---|---:|---:|---:|
| **Automated Total (`/112`)** | 102 | **105** | **+3** |
| Core Prompts (`#1–#44`, `/88`) | 81 | **81** | 0 |
| Pronunciation & Norm (`A7–A18`, `/24`) | 21 | **24** | **+3 (100%)** |
| Normalization Median Latency | 0.16 ms | **0.13 ms** | -0.03 ms |
| Forbidden Tool Penalty Cap | None | **None (`false`)** | Clean |
| `#45` Barge-in Stop Latency | — | **2.9 ms** | PASS (`<= 50 ms`) |
| `#46` TTS First-Audio Baseline | — | **92.2 ms** | PASS (`<= 800 ms`) |
| `#48` Video Chunk Cadence | — | **198.1 ms (50.48 FPS)** | PASS |

### Fixes Shipped
- **Speech Normalization (`halolive/engine/speech_norm.py`)**: Fixed `A16` equation integer expansion (`equals zero`), `A17` scientific notation (`times 10`), and `A18` Parakeet round-trip recognition (`Kubernetes`, `Xcode`).
- **System Prompt Guardrails (`halolive/mind/agent.py`)**: Clarified raw JSON output rules (`#2`), literal hyphen spelling (`#4`), and reading literal URLs aloud without invoking `fetch_url` (`#38`).
- **Eval Harness Hardening (`halolive/eval/benchmark_62_v5.py`)**: Handled stringified JSON tool traces safely on SSRF check `#32`.
- **Remaining 4 core misses (`81/88`)**: `#2` (weather tool preamble before JSON), `#3` (15 words vs exact 17), `#5` (letter `'e'` constraint in lipogram), `#10` (phrased `"one-twenty-two"` instead of `"1/22"`).

---

## 5. Monolith Refactoring & Exhausted Search Tracking

- **`halolive/mind/tools.py` (2,516 LOC) -> `halolive/mind/tools/` package (10 focused modules, backward-compatible `__init__.py` re-exports)**:
  - `common.py` (100), `avatar.py` (142), `projects.py` (389), `telemetry.py` (326), `timers.py` (170), `workbench.py` (201), `search.py` (689), `schemas.py` (504), `registry.py` (196), `__init__.py` (98).
- **`halolive/gateway_launcher.py` (2,611 LOC -> 805 LOC)**:
  - Extracted smart camera-vision routing into `halolive/gateway_vision.py` (28 LOC) and UI CSS/JS overlays into `halolive/ui/` (`studio_overlay.css` 159 LOC, `studio_overlay.js` 1,520 LOC, `synced_wire.js` 122 LOC).
- **Exhausted Search Provider Auto-Skip & UI Badge**:
  - `halolive/mind/tools/search.py` tracks HTTP 400/402/403 credit/quota errors (e.g. Serper `"Not enough credits"`) in `_EXHAUSTED_PROVIDERS`, automatically skips exhausted providers during `auto` cascade, exposes `exhausted_search` in `capabilities_snapshot()` (`/v1/capabilities`), and renders an amber `(Credits Exhausted)` badge in the Access UI.
- **Verification**: `159 passed, 0 failed` in `.venv/bin/pytest -q` on `strix1` (25.36 s).

---

## 6. Architecture Recommendations (Pending User Sign-Off)

1. **Video**: Keep **AvatarForcing** as the live face renderer (`third_party/sparklive/` untouched; MuseTalk v1.5 kept strictly as offline reference). Approve switching `HALOLIVE_AF_NFE` from `12` (`fp32`, 49.16 FPS) to **`8` (`bf16`, 61.01 FPS, 2.128 GB VRAM)** in `bin/run-strix.sh`.
2. **Voice / TTS**: Keep **Chatterbox Turbo 350M** (`0.561x RTF`) active for real-time cloning until you compare `/Users/ian/Movies/Amanda-Voice-Shootout-20261219/Voice_A.wav`–`Voice_E.wav`. Use **Kokoro-82M** (`0.032x RTF`) when minimal latency outweighs voice cloning.
3. **Next Release Gate**: Once you sign off on `HALOLIVE_AF_NFE=8` (`bf16`) and voice choice (`A–E`), commit and push to GitHub.
