# StrixLive Engineering Handoff & Resume Guide

**Repo:** `itrimble/strixlive` (`github.com/itrimble/strixlive` · live site `https://strixlive.remnantsecurity.com/` · local workspace `/Volumes/nas/projects/halolive-0.2`)  
**Last Updated:** 2026-12-23  
**Target Hardware:** Bosgame M5 Strix Halo (`strix1` · AMD Ryzen AI Max+ 395 · Radeon 8060S `gfx1151` · 128 GB unified memory · ROCm 10.2.0 / PyTorch `2.15.0+rocm10.2.0`)

Use this document to resume work cleanly in **any** coding harness (Claude Code, Codex, OpenCode, Cursor, Antigravity CLI, etc.) without losing architectural decisions, machine layout, test gates, or verified benchmarks.

---

## 1. Machine Topology & Access

| Host / Path | Role | Notes |
|---|---|---|
| macOS MBP (`/Volumes/nas/projects/halolive-0.2`) | Primary Git workspace & browser client | Access UI via SSH tunnel: `ssh -N -L 8795:127.0.0.1:8790 -L 8791:127.0.0.1:8791 strix1` → open `http://localhost:8795` |
| `strix1` (`~/halolive-0.2`) | Primary live runtime & ROCm test host | Runs `strixlive.service` (`systemd --user`, `:8791` engine + `:8790` gateway), `flm serve` XDNA2 NPU sidecar (`:13307`), and external LLM container `halogen` (`:18102`) |
| `strix2` (`~/halolive-0.2`) | Clean standby mirror | Synced through 3-chip Hybrid NPU + telemetry commits. Keep **zero** StrixLive engine/gateway processes running on `strix2` unless explicitly switching hosts. |

---

## 2. Hard Invariants (Do Not Break)

1. **`third_party/sparklive/` MUST remain completely unmodified.** All UI branding, PiP controls, Engine Stack readout, AV switcher, Memory tab, Motion v2 controls, VAD overrides, and HTTP proxies are injected cleanly through `halolive/gateway_launcher.py`. Enforced by `tests/test_repo_contract.py`.
2. **Never restart, reconfigure, or stop the external `halogen` container (`127.0.0.1:18102`, port `8730`/`8731`) on `strix1`.** Only restart StrixLive (`halolive.engine.server` / `halolive.gateway_launcher` via `bin/run-strix.sh`).
3. **Never touch `amd_verified: false` flags.** Server `/health`, `/v1/live/next_chunk` (`x-halolive-amd-verified: 0`), and `require_unverified()` enforce honest reporting (`test_server_refuses_a_backend_that_claims_amd_verification`).
4. **Never commit model weights, personal photos, SQLite databases, `.env`, or scratch files.** `.gitignore` excludes `.venv/`, `.venv-liveportrait/`, `weights/`, `media/`, `*.sqlite*`, `*.db`, `avatar-*.png`, `.env*`, `bench50*/`.
5. **Keep unit tests green** on `strix1` after any change: `ssh strix1 'cd ~/halolive-0.2 && .venv/bin/pytest -v'`.

---

## 3. Current Architecture & What Is Built

### StrixLive v0.4 Realtime Presence & Duplex Stack (`strix1`, 7/7 Verified)
- **Pillar 1 — Native Reactive Listening (`halolive/video/avatarforcing.py`, `avatarforcing_worker.py`, `/v1/live/listen_feed`):** 2-branch CFG (`[uncond, cond(pink, user_wa, user_motion)]`, `HALOLIVE_AF_U_CFG=1.5`) keeps batch=2 speed & `0 GB` extra VRAM, measured at **`64.61 FPS`** (`154.8 ms`/block, `61.6 FPS` end-to-end with user camera motion).
- **Pillar 2 — Pipecat Smart Turn v3.2 CPU ONNX (`halolive/turn_detector.py`, `weights/smart-turn-v3/smart-turn-v3.2-cpu.onnx`):** Pure-NumPy Whisper 80-mel extractor (`0.0000` MAE vs HuggingFace `WhisperFeatureExtractor`), runs concurrently with STT in **`19.17 ms` median CPU** (`0%` GPU), `0.9901` complete mean prob vs `0.0199`/`0.0206` mid-sentence cuts.
- **Pillar 3 — Chatterbox Turbo Token-Chunk Streaming (`halolive/engine/chatterbox_voice.py`, `tts.py`, `backends.py`):** Streams 16-token chunk 0 + 28-token subsequent chunks through 2-step S3Gen with 14 ms cosine crossfade + instant mid-stream barge-in, slashing live Amanda TTFA from **`3,176.6 ms`** → **`389.6 ms` median (`294.9 ms` warm, `8.15×` faster, `0.518 RTF`)** + 0 ms tool-wait visual micro-cues.
- **Pillar 4 — CPU Visual Presence & NPU Ambient Glance (`halolive/video/presence_tracker.py`, `weights/mediapipe/face_landmarker.task`):** 3.6 MB MediaPipe `FaceLandmarker` (`11.83 ms` median CPU, `0%` iGPU) extracts 478 landmarks, 52 ARKit blendshapes, 3D yaw/pitch gaze, and nod/shake gestures while triggering async `qwen3.5:2b` NPU scene glances on arrival/change.
- **Pillar 5 — CPU Prosody + Active Backchanneling + Studio Audio Polish (`halolive/engine/prosody.py`, `tts.py`):** **`2.43 ms` CPU** vocal affect cueing into 35B, silent listening nods during long incomplete pauses, and soft-knee RMS loudness leveling + `-54 dBFS` room-tone floor.
- **Pillar 6 — Client WebGL CAS Sharpening & Living Studio Backdrop (`halolive/ui/modules/08_visual_enhance.js`, `studio_overlay.css`):** Browser-side FidelityFX-style 5-tap CAS shader + warm studio grade + time-of-day backdrop (`0%` server GPU, `third_party/sparklive/` untouched).
- **Pillar 7 — Hangout / Omni Full-Duplex Router & 3DGS Bridge (`halolive/s2s/duplex_router.py`, `halolive/video/gs3d_bridge.py`, `/v1/presence/status`, `/v1/video/backends`):** Live `cascade | hangout | omni` switching in Settings + `VideoBlockRunner` external 3DGS bridge.

### Core Live Pipeline & 3-Chip NPU Sidecar (`strix1`)
- **3-Chip XDNA2 NPU Sidecar & Live Telemetry (`halolive/engine/npu_sidecar.py`, `bin/run-npu-sidecar.sh`):** FastFlowLM (`flm serve qwen3.5:2b -a whisper-v3:turbo --pmode performance --port 13307`, **`1.32 s`** boot) runs async episodic memory summaries, proactive briefings, optional vision, and 0%-iGPU standby Whisper fallback. Default policy is **Hybrid** (`vision_offload: "off"`, `memory_summaries: true`, `proactive_briefings: true`, `stt_mode: "auto"`). Live call/latency counters (`npu_telemetry()`) and sysfs `gpu_busy_pct` surface via `/v1/npu/status`, `/health`, and the **Engine → Stack** drawer. `strixlive.service` runs under `systemd --user`; `flm serve` requires `LimitMEMLOCK=infinity`, so install `/etc/systemd/system/strixlive-npu.service` as a system unit (see `docs/STRIX_HALO_SETUP.md` §4B) because unprivileged `systemd --user` inherits an 8 MB hard memlock cap.
- **Face (`AvatarForcing`, `NFE=8`, `bf16` flow, `HALOLIVE_AF_A_CFG=3.5`, `HALOLIVE_AF_SHARPEN=0.12`, `HALOLIVE_AF_CLOSURE_BOOST=0.65`):** **`61.01 FPS`** (`163.9 ms` / 10-frame chunk, `2.128 GB` peak alloc) vs `49.16 FPS` (`NFE=12 fp32`) and **`31.17 FPS`** (`MuseTalk v1.5 fp16_bs8`, `3.256 GB`) in [`benchmark_video_shootout.py`](halolive/eval/benchmark_video_shootout.py), with pink-noise tails, pause-gated RoPE reanchoring, and DIS optical-flow transitions.
- **Voice (`Kokoro-82M` / per-entity `tts.txt` -> `Chatterbox Turbo 350M` / `Qwen3-TTS-12Hz-0.6B-Base`):** Dec 19 shootout medians on `strix1`: **Kokoro** `161.3 ms` (`0.032× RTF`; `92.2 ms` baseline turn), **Chatterbox Turbo** `2,062.4 ms` (`0.561× RTF`), **Qwen3-0.6B `xvec`** `3,518.0 ms` (`0.939× RTF`), and **Qwen3-0.6B ICL** **`4,337.6 ms` (`0.936× RTF`)** after `halolive/engine/qwen3_voice.py` pinned `ROCBLAS_USE_HIPBLASLT=0` (**14.4% faster** than `HIPBLASLT=1` `5,066.0 ms` / `1.334× RTF`).
- **Mind & Modular 81-Tool Hub (`halogen-qwen4-35b-a3b` on `:18102`):** `halolive/mind/tools.py` split into 10 focused modules under `halolive/mind/tools/`; **49 built-in tools + 32 MCP tools** (`shared-brain`, `fleet-machines`, `brave-search`, `cua-driver`); **21 Connectors Hub** (`halolive/mind/connectors.py`, `knowledge.py`, `outlook.py`, `personal.py`) with BYOK keys, native Notion & Obsidian hooks, Outlook OAuth, Mac Companion (`bin/strixlive-companion.py`), auto-skipping quota-exhausted search providers, and **Full Bash Access** safety warnings.
- **Sub-5ms TTS Speech Normalizer (`halolive/engine/speech_norm.py`):** Regex/table normalizer hits **`24 / 24` (100%)** on `bench62_v5` `A7–A18` Parakeet roundtrips (`0.13 ms` median) after fixing `A16` equation integer expansion, `A17` scientific notation, and `A18` `Kubernetes`/`Xcode` ASR matching.
- **Local Studio Portrait Gen (`halolive/video/portrait_gen.py`):** Isolated on-demand subprocess (`ZImagePipeline` / `FluxPipeline`) behind `POST /v1/images/generations` (`74.3 s` / `0 GB` VRAM retained).
- **Ears (`Parakeet-TDT-0.6B-v3` + `Silero VAD ONNX`):** `~79–163 ms` ROCm ASR, **`2.9 ms`** live barge-in stop (`halolive/vad.py`), and `IncompleteTurnMerger`.
- **Zoom A/V Lab, Responsive Desktop + Touch Mobile UI (`halolive/local_av.py`, `halolive/ui/`):** Extracted gateway UI into `halolive/ui/studio_overlay.css`, `studio_overlay.js`, and `synced_wire.js`; added 17 V4L2 camera sliders + Web Audio VU loopback + speaker chime test, collapsible `#strixTopDock`, touch-adaptive mobile bottom sheets, floating `#pip-tools`, `visualViewport` keyboard offsets, and `bin/enable-tailscale-https.sh`.

### Persistent Memory v2 (`halolive/mind/memory.py`, `halolive/mind/embeddings.py`)
- **Embedding Model Selection (Researched & Benchmarked on `strix1` CPU `bfloat16`, 0% GPU contention):**
  | Model | Size / Dim | Single Query Latency | Calibration & Separation | Status |
  |---|---|---|---|---|
  | **`EmbeddingGemma 2`** (`/home/ian/models/extras/embeddinggemma-2`) | 270M text backbone / `768d` | **`35.2 ms`** encode · **`87.0 ms`** warm E2E SQLite recall (`5.66 s` cold load) | Apache-2.0; relevant `>= 0.72` vs unrelated `0.54–0.58` (`floor=0.67`) | **Primary default** |
  | `Qwen3-Embedding-0.6B` (`/home/ian/models/media/ACE-Step-Ace-Step1.5/Qwen3-Embedding-0.6B`) | 0.6B / `1024d` | `80.4 ms` encode (`0.60 s` load) | Relevant `>= 0.40` vs unrelated `0.07–0.19` (`floor=0.36`) | **Automatic fallback** |
  | SQLite FTS5 BM25 + recency | Zero weights | `< 2 ms` | Exact/stem matching | **CI / offline fallback (`HALOLIVE_EMBED_MODEL=off`)** |
- **Durable Storage:** `~/.local/share/halolive/memory.sqlite` (SQLite WAL + `facts`, `episodes`, `meta`, `facts_fts`, `episodes_fts`), auto-migrates legacy `~/.cache/halolive-sparklive/memory.json` once, and backs up corrupt JSON/SQLite to `*.corrupt.<ms>`.
- **All 8 Memory Bugs Fixed & Tested (`tests/test_memory_v2.py`):**
  1. Case-insensitive `"My name is Dana."` / `"my name is Dana."` extraction (`_NAME_RE`).
  2. `"My dog is named Fido."` / `"called"` extraction (`_REL_RE`).
  3. Forget / negation exclusion (`_NEGATION_EXCLUDE_RE`) prevents re-saving `"Forget that..."` or `"Don't remember that..."`.
  4. Multiple `"I prefer ..."` facts derive distinct slugged keys (`preference_<slug>`) instead of overwriting one key.
  5. `recall_memory(query)` always runs hybrid FTS5 + embedding filtering when `query` is non-empty (no `<= 10` dump-all).
  6. Capacity eviction (`_MAX_FACTS=100`) drops oldest `updated_at`, never alphabetically.
  7. Durable DB outside `~/.cache`.
  8. Corrupt files backed up instead of wiped.
- **Continuity & Privacy Features:** Shared (`shared`) vs avatar-scoped (`amanda`, `velvet`) facts; non-blocking background session summarizer (`episodes` table + `open_loops`) with gentle open-loop follow-up continuity cue in `load_context_block()`; `set_conversation_privacy` tool + `"Don't remember this conversation"` phrase detection; `X-StrixLive-NoMemory: 1` header isolating `bench50_v4` runs; `<redacted>` tool logging in `agent.py`; `/v1/memory/*` REST & gateway proxy endpoints + Studio **Memory** drawer tab.

### Motion Forge v2 (`halolive/video/liveportrait_forge.py`, `_liveportrait_worker.py`, `pose_match.py`, `motion_forge.py`, `avatarforcing_worker.py`)
- **Isolated LivePortrait Runtime:** `KwaiVGI/LivePortrait` cloned + weights downloaded into `weights/liveportrait-src/`, running via isolated `.venv-liveportrait` (shares ROCm PyTorch 2.15 via `.pth`, uses CPU `onnxruntime` for InsightFace + `ROCm fp16` for Warping/SPADE/Stitching: **15.33 s** per 30f clip vs `42.28 s` in `fp32`).
- **Transitions & Playback Fixes:**
  - `pose_match.py` extracts normalized face yaw/pitch/eye/mouth features (`extract_frame_pose`, `pose_distance`, `select_best_entry_index`, `trim_to_block_multiple`).
  - `avatarforcing_worker.py` bypasses full-frame pixel dissolves (`smooth_bridge=0`) when LivePortrait clips match canonical neutral entry/exit poses, and trims excess tail frames (`len % 10 == 0`) instead of repeating frozen frames when `pose_matched=True`.
  - `backends.py` keys `_idle_clip_cache` by `(entity, clip_id, mtime_ns)`, invalidates on every forge/render/variant/rollback, and picks matching mood variants randomly with repeat avoidance.
  - `gateway_launcher.py` fixes upstream SparkLive's `soft -> warm` mood remap (`soft: "soft"`) and adds Studio **Motion Forge v2** controls + Active vs LTX Rollback `<video>` preview.
- **Amanda Pilot Status (`strix1`):** Both `smile` (upgraded from `phone-portrait` to **`phone-aligned`**, `2.80 s`, `70` frames, `0.88 s` lips apart vs `2.52 s`, median transition change `2.39` vs `5.63`, `84/84` offline checks; `phone-quiet-aligned`, `phone-natural`, `phone-portrait` alternates kept) and `laugh` (**`phone-chuckle-aligned`**, with `laugh__legacy-20261216.mp4` rollback) are active on `strix1` via Motion Forge v2 **Compare / Use take** controls from `motion-preview.patch`, alongside `IMG_5330/5331` idles (`idle-curious`, `idle-warm`, `idle-think`), `wink`, `nod`, `head-shake`, and her `5.12 s` `voice_ref.{wav,txt}` + `tts.txt=chatterbox` (rollback backups kept at `strix1:~/.config/halolive/motion_clips/amanda.backup-20261217` and `voice_ref.backup-792s.{wav,txt}`). Offline transition audits reduced abrupt `>20 px` boundary jumps from `52` to `0`, and explicit gestures/moods preempt queued idle clips while yielding cleanly to speech.

### Public Repo Video Demos (`docs/assets/demos/`)
Rendered on `strix1` using `Kokoro-82M` + `AvatarForcing` (`NFE=12`) + `LivePortrait` (Human ROCm `fp16` + Animal `fp32`) and linked in [`README.md`](README.md):
- `90s-rock-frontman.{mp4,gif}` (11.6 s, `AvatarForcing` + `bm_george`)
- `orange-alley-cat.{mp4,gif}` (9.6 s, `LivePortraitWrapperAnimal` `fp32` + `am_puck`)
- `declaration-of-independence.{mp4,gif}` (14.8 s, `AvatarForcing` + `bm_lewis`)
- `expressions-moods-showcase.{mp4,gif}` (20.0 s, `AvatarForcing` spoken intro + `LivePortrait` `Wink`, `Nod`, `Head Shake`, `Smile`, `Curious`, `Thoughtful`, `Calm Presence`)

---

## 4. Exact File & Artifact Paths on `strix1`

| What | Location on `strix1` |
|---|---|
| Repo root & primary venv | `~/halolive-0.2` · `~/halolive-0.2/.venv` |
| Isolated LivePortrait venv | `~/halolive-0.2/.venv-liveportrait` |
| LivePortrait repo + weights | `~/halolive-0.2/weights/liveportrait-src` |
| EmbeddingGemma 2 weights (768d) | `/home/ian/models/extras/embeddinggemma-2` |
| Qwen3-Embedding-0.6B fallback | `/home/ian/models/media/ACE-Step-Ace-Step1.5/Qwen3-Embedding-0.6B` |
| Durable SQLite Memory DB | `~/.local/share/halolive/memory.sqlite` (migrated from `~/.cache/halolive-sparklive/memory.json`) |
| Projects FTS5 DB | `~/.cache/halolive-sparklive/projects_fts.sqlite` (`5,453` docs) |
| Persona assets (e.g. Amanda) | `~/.config/halolive/entities/amanda/` (`portrait.png`, `persona.md`, `voice_ref.{wav,txt}`, `tts.txt`, `kokoro_voice.txt`) |
| Motion clips & LTX rollbacks | `~/.config/halolive/motion_clips/<entity>/` (`masters/`, `rollback_ltx/`, `*.mp4`, `*.meta.json`) |
| Driving performance library | `~/.config/halolive/performances/` (`index.json`, `gestures/nod_clean.pkl`, `neutral/idle_warm_clean.pkl`) |

---

## 5. Operations & Verification Cheat Sheet

```bash
# 1. Sync macOS changes to strix1 and strix2 (never touch third_party/sparklive/ or untracked avatar-*.png!)
rsync -az --exclude '__pycache__' --exclude '*.pyc' --exclude '._*' --exclude 'avatar-*.png' \
  /Volumes/nas/projects/halolive-0.2/halolive \
  /Volumes/nas/projects/halolive-0.2/tests \
  /Volumes/nas/projects/halolive-0.2/bin \
  /Volumes/nas/projects/halolive-0.2/README.md \
  /Volumes/nas/projects/halolive-0.2/HANDOFF.md \
  strix1:~/halolive-0.2/

# 2. Run full test suite on strix1 (latest: 190 passed, 0 failed, rc=0)
ssh strix1 'cd ~/halolive-0.2 && .venv/bin/pytest -q'

# 3. Restart StrixLive cleanly on strix1 (leaves halogen-18102 & flm serve untouched)
ssh strix1 'systemctl --user restart strixlive.service'

# 4. Verify health, entity switch, Memory v2, and Motion Forge v2
ssh strix1 'curl -sf -X POST http://127.0.0.1:8790/v1/live/switch -H "Content-Type: application/json" -d "{\"entity\":\"amanda\"}" && echo "" && \
curl -sf http://127.0.0.1:8790/health | python3 -m json.tool | grep -E "entity|memory|motion" && \
curl -sf "http://127.0.0.1:8790/v1/memory/overview?entity=amanda" | head -c 300 && echo "" && \
curl -sf "http://127.0.0.1:8790/v1/motion/v2/status?entity=amanda" | head -c 300'

# 5. Re-run bench62_v5 & CUA benchmarks on strix1
ssh strix1 'cd ~/halolive-0.2 && .venv/bin/python -m halolive.eval.benchmark_62_v5 --url http://127.0.0.1:8790 --engine-url http://127.0.0.1:8791 --mode full --out /tmp/bench62_v5'
ssh strix1 'cd ~/halolive-0.2 && .venv/bin/python -m halolive.eval.benchmark_cua_models --url http://127.0.0.1:18102/v1 --model halogen-qwen4-35b-a3b --out /tmp/cua_bench_halogen.json'

# 6. Confirm strix2 stays clean (zero running StrixLive servers)
ssh strix2 'pgrep -af "halolive\.engine|halolive\.gateway_launcher|webrtc_gateway" || echo "STRIX2_CLEAN"'
```

---

## 6. Recommended Next Workstreams & Latest Benchmark Baseline

- **Latest Verified Scores on `strix1` (`amanda` · `81` live tools across `4` MCP servers · `21` Connectors · 3-chip Hybrid default):**
  - `bench62_v5` (Dec 22 post-NPU): **`108 / 112`** auto (**`84 / 88`** core + **`24 / 24` (100%)** TTS pronunciation `A7–A18`, `0` forbidden calls, `0.15 ms` norm median; only `#2` filler, `#3` 15w, `#43` 89w missed); live barge-in **`4.1 ms`**, Kokoro baseline **`89.0 ms`**, video chunk **`156.5 ms`** (`63.9 FPS`).
  - **XDNA2 45s 3-Mode Concurrent Soak** (`docs/benchmarks/2026-12-21-xdna2-npu-soak.md`): Hybrid beat iGPU-only across every interactive metric (`9.08 ms` vs `97.86 ms` TTFT, `p95 10.55 ms` vs `331.43 ms`, **`61.61 FPS`** vs `49.02 FPS`, `2,079 ms` vs `2,613 ms` Chatterbox TTS, **`0.0%`** vs `15.3%` `>=95%` GPU saturation, `0` errors).
  - **XDNA2 180s Sustained Hybrid Endurance Soak** (`docs/benchmarks/2026-12-22-npu-hybrid-endurance.json`): `47` 35B turns (**`9.88 ms`** med TTFT, `p95 31.96 ms`), `151` AvatarForcing chunks (**`60.30 FPS`** med, min **`28.76 FPS`**), `24` Chatterbox calls (`2,103 ms` med), `21` sidecar cycles, **`0.7%`** `>=95%` GPU, **`89.0°C`** max, RSS **`+3.74%`** engine / **`+2.48%`** `flm`, **`0`** errors.
  - `pytest -q`: **`177 passed` (`0` failed, `rc=0`)** on `strix1`; `strix2` synced & verified service-clean.
  - **NAS Sync Guard:** `/halolive-0.2/` added to `/Volumes/nas/projects/_inventory/_sync/rsync-excludes-backup.txt` on Dec 22 so `M4-Mini`'s nightly `sync-projects.sh nas` cannot overwrite `.git` or revert the NAS checkout.
  - `benchmark_video_shootout`: **`AvatarForcing NFE=8 bf16`** **`61.01 FPS`** (`163.9 ms`, `2.128 GB`) vs `MuseTalk v1.5 fp16_bs8` **`31.17 FPS`** (`3.256 GB`) and `FlashHead Pro` `2.26 FPS`.
  - `benchmark_cua_models`: **`12 / 14`** (`halogen-qwen4-35b-a3b` · `432.2 ms` TTFT · `67.8 tok/s`) vs **`7 / 14`** (`unsloth/Muse-Glimmer-30B-GGUF:UD-Q4_K_XL` · `10.3–18.7 s`/turn).
  - `bench50_v4`: **`84 / 88`** auto · `4 / 6` live (peak `6 / 6` live).
  - `bench50_v3`: **`78 / 88`** auto · `5 / 6` live (`80 / 88` / `6 / 6` peak).
  - `bench50_v2`: **`82 / 88`** (`39×2, 4×1, 1×0`).
  - `pytest -q`: **`172 passed` (`0` failed, `rc=0`)** on both `strix1` and restored warm-standby `strix2`.
- **Remote Phone Mic, UI Modularization & Mac Companion (`v0.3.1`):**
  - Tailscale HTTPS auto-detection (`_detect_tailscale_https_url()`, `/health` `https_url`, SparkLive `talkHere` rewrite), `#strixHttpsBanner` HTTP redirect pill, and resilient `getUserMedia` fallback (`OverconstrainedError`/`NotFoundError`/`NotReadableError` -> plain `{audio, video}`) for iPhone Safari / Android Chrome.
  - `halolive/ui/studio_overlay.js` split cleanly into 7 ordered modules (`halolive/ui/modules/01_pip_av_prefs.js`–`07_bootstrap.js`), assembled by `gateway_launcher._load_studio_overlay_js()`.
  - `bin/install-mac-companion.sh` + `--token-file` in `bin/strixlive-companion.py` wiring `com.ian.strixlive-companion` LaunchAgent to `strix1` (`100.98.101.19:8796`, verified connected).
1. **Live Visual & Voice Walkthrough on `http://localhost:8795`:** Open Express, Motion (v2 Active vs LTX Rollback comparison), Memory tab (fact edit/delete, search, `"Don't remember call"`, `"Summarize now"`), Engine Stack (`Tools` & `MCP`), C922 `⇄` mirror toggle, and subjectively check Amanda's `5.12 s` Chatterbox voice clone + `closure_boost=0.65` bilabial lip closures.
2. **Record Custom Consented Performer Clips on C922:** Record 3 natural takes per mood/gesture (`neutral`, `listening`, `thinking`, `happiness`, `gestures`, `personality`) into `~/.config/halolive/performances/` and batch-render Amanda's full variant bank in `.venv-liveportrait` so `wink`, `nod`, `smile`, and all mood idles rotate seamlessly with randomized repeat-avoidance, plus capture a cleaner 15–30 s solo voice sample when available.
