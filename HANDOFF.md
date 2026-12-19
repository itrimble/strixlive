# StrixLive Engineering Handoff & Resume Guide

**Repo:** `itrimble/strixlive` (`github.com/itrimble/strixlive` · live site `https://strixlive.remnantsecurity.com/` · local workspace `/Volumes/nas/projects/halolive-0.2`)  
**Last Updated:** 2026-12-18  
**Target Hardware:** Bosgame M5 Strix Halo (`strix1` · AMD Ryzen AI Max+ 395 · Radeon 8060S `gfx1151` · 128 GB unified memory · ROCm 10.2.0 / PyTorch `2.15.0+rocm10.2.0`)

Use this document to resume work cleanly in **any** coding harness (Claude Code, Codex, OpenCode, Cursor, Antigravity CLI, etc.) without losing architectural decisions, machine layout, test gates, or verified benchmarks.

---

## 1. Machine Topology & Access

| Host / Path | Role | Notes |
|---|---|---|
| macOS MBP (`/Volumes/nas/projects/halolive-0.2`) | Primary Git workspace & browser client | Access UI via SSH tunnel: `ssh -N -L 8795:127.0.0.1:8790 -L 8791:127.0.0.1:8791 strix1` → open `http://localhost:8795` |
| `strix1` (`~/halolive-0.2`) | Primary live runtime & ROCm test host | Runs `halolive.engine.server` (`127.0.0.1:8791`), `halolive.gateway_launcher` (`0.0.0.0:8790`), and external LLM container `halogen` (`127.0.0.1:18102`) |
| `strix2` (`~/halolive-0.2`) | Clean standby mirror | Sync code only via `rsync`. Keep **zero** StrixLive engine/gateway processes running on `strix2` unless explicitly switching hosts. |

---

## 2. Hard Invariants (Do Not Break)

1. **`third_party/sparklive/` MUST remain completely unmodified.** All UI branding, PiP controls, Engine Stack readout, AV switcher, Memory tab, Motion v2 controls, VAD overrides, and HTTP proxies are injected cleanly through `halolive/gateway_launcher.py`. Enforced by `tests/test_repo_contract.py`.
2. **Never restart, reconfigure, or stop the external `halogen` container (`127.0.0.1:18102`, port `8730`/`8731`) on `strix1`.** Only restart StrixLive (`halolive.engine.server` / `halolive.gateway_launcher` via `bin/run-strix.sh`).
3. **Never touch `amd_verified: false` flags.** Server `/health`, `/v1/live/next_chunk` (`x-halolive-amd-verified: 0`), and `require_unverified()` enforce honest reporting (`test_server_refuses_a_backend_that_claims_amd_verification`).
4. **Never commit model weights, personal photos, SQLite databases, `.env`, or scratch files.** `.gitignore` excludes `.venv/`, `.venv-liveportrait/`, `weights/`, `media/`, `*.sqlite*`, `*.db`, `avatar-*.png`, `.env*`, `bench50*/`.
5. **Keep unit tests green** on `strix1` after any change: `ssh strix1 'cd ~/halolive-0.2 && .venv/bin/pytest -v'`.

---

## 3. Current Architecture & What Is Built

### Core Live Pipeline (`strix1`)
- **Face (`AvatarForcing`, `NFE=12`, `HALOLIVE_AF_A_CFG=3.5`, `HALOLIVE_AF_SHARPEN=0.12`, `HALOLIVE_AF_CLOSURE_BOOST=0.65`):** `~194–207 ms` per 10-frame 400 ms chunk (`48.4–51.4 FPS`, ~2× real time; measured `195.9 ms` / `51.04 fps` with closure boost enabled) at `512×512 @ 25 fps`, with active-speech `wav2vec2` normalization, acoustic closure detection (`detect_closure_frames`) for pauses/pre-plosive stop closures, `-50 dBFS` shaped pink-noise tail padding (zero OOD zero-pads), pause-gated RoPE KV reanchoring (`maybe_reanchor_idle`), 0%-GPU idle ping-pong cache, and DIS optical-flow transitions (`clip_joins.py`: `inset_joins`, `inset_entry_join`, `flow_bridge`) + explicit gesture/mood preemption.
- **Voice (`Kokoro-82M` / per-entity `tts.txt` -> `Chatterbox Turbo 350M` / `Qwen3-TTS-12Hz-{0.6B,1.7B}-Base`):** Hot-swappable via `/v1/live/tts`, Studio UI, `/v1/live/voice_ref` (custom `.wav` upload + auto-ASR transcript), or per-entity `tts.txt` (`amanda/tts.txt=chatterbox`). Measured A/B on `amanda/voice_ref.wav`: **Chatterbox Turbo** runs at **`1.46–2.15 s` warm (`0.457–0.523× RTF`, >2× real time)** vs **`Qwen3-TTS-1.7B-Base` ICL** at **`5.69–7.79 s` warm (`1.461–1.809× RTF`)** (`fish_speech` not installed in `.venv`), so Amanda keeps `chatterbox` live while `default_qwen3_dir()` auto-falls back to `~/models/media/Qwen-Qwen3-TTS-12Hz-1.7B-Base`. Includes `trim_speech_silence()`, `_trim_edge_silence_pair()` (`2.06 s` measured pause gap), `HALOLIVE_QWEN3_XVEC=0` ICL default, sentence/clause splitting, and speaker-synced live captions.
- **Mind (`halogen-qwen4-35b-a3b` on `:18102` · 56 Live Tools):** Native OpenAI streaming tool loop (`halolive/mind/agent.py`), Codex-style **Access & Capabilities** control plane (`capabilities.py`, `ApprovalQueue` interactive *Approve Once / Deny* gates), multi-provider web search (`Brave` `836 ms` + `Tavily` `871 ms` + `Exa` `1,319 ms`, skipping exhausted Serper cleanly), **Tutor Mode** (`tutor.sqlite` for any subject + quizzes), **Plain-English Stage Cards** (`narration.py`), **Worktree Coding Dispatcher** (`agent_dispatcher.py`), **VBD Voice Bridge** (`vbd_bridge.py`, `/v1/vbd/dictate`), Hugging Face / GitHub read-only hub tools, **32 built-in tools**, plus **24 MCP tools** across 4 servers (`shared-brain` `6`, `fleet-machines` `4`, `brave-search` `2`, `cua-driver` `12` with mutating GUI actions gated through `ApprovalQueue`). CUA benchmark: `halogen-qwen4-35b-a3b` scored **`12/14`** (`432 ms` TTFT, `67.8 tok/s`) vs `Muse-Glimmer-30B-UD-Q4_K_XL` **`7/14`** (`10.3–18.7 s`/turn).
- **Sub-5ms TTS Speech Normalizer (`halolive/engine/speech_norm.py`):** Regex/table normalizer for currency, US dates, IPv4/CIDR & `::1`, semver, units, `Dr.`/`St.`, heteronyms, CLI flags/paths, math/sci-notation, and tech dictionary (`0.16 ms` median, `21/24` on `bench62_v5` `A7–A18` Parakeet roundtrips, zero `$ / ^ ~ ° √` leaks). Also hardened `_parse_obfuscated_ipv4()` SSRF guard for `0x7f000001` hex/octal/integer loopbacks.
- **Local Studio Portrait Gen (`halolive/video/portrait_gen.py`, `_portrait_gen_worker.py`):** Isolated on-demand subprocess (`ZImagePipeline` / `FluxPipeline`) behind `POST /v1/images/generations` and `capabilities.image_gen: true` (`0 GB` VRAM retained after exit). Verified `z-image-turbo` `768×768` (`steps=8`) on `strix1` in `74.3 s` with zero impact to live `AvatarForcing` speed (`196.5 ms / chunk`, `50.89 fps`).
- **Ears (`Parakeet-TDT-0.6B-v3` + `Silero VAD ONNX`):** `~79–163 ms` ROCm ASR, `0.055 ms/frame` CPU VAD (`HALOLIVE_VAD_HANGOVER_MS=550`), speaking echo-guard, `IncompleteTurnMerger`, and `0.8–3.0 ms` barge-in (`halolive/vad.py`).
- **Always-On Camera & Gateway UI (`halolive/local_av.py`, `halolive/gateway_launcher.py`):** Direct Logitech C922 `/dev/video0` MJPEG passthrough (`20.3 fps`, `3.5%` gateway CPU), Host/Browser video & mic switcher, draggable/resizable/mirrored PiP, top-bar hostname+latency pill (`strix1 · ... ms`), and live Engine **Stack** readout (`Memory`, `Tools`, `MCP` synced dynamically from `/health`).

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
- **Amanda Pilot Status (`strix1`):** `smile` active variant upgraded from `phone-portrait` to **`phone-aligned`** (`2.80 s`, `70` frames, `0.88 s` lips apart vs `2.52 s`, median transition change `2.39` vs `5.63`, `84/84` offline checks; `phone-quiet-aligned`, `phone-natural`, `phone-portrait` original rollback, and `laugh__phone-chuckle-aligned` staged with Motion Forge v2 **Compare / Use take** controls from `motion-preview.patch`), alongside `IMG_5330/5331` idles (`idle-curious`, `idle-warm`, `idle-think`), `wink`, `nod`, `head-shake`, and her `5.12 s` `voice_ref.{wav,txt}` + `tts.txt=chatterbox` (rollback backups kept at `strix1:~/.config/halolive/motion_clips/amanda.backup-20261217` and `voice_ref.backup-792s.{wav,txt}`). Offline transition audits reduced abrupt `>20 px` boundary jumps from `52` to `0`, and explicit gestures/moods preempt queued idle clips while yielding cleanly to speech.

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

# 2. Run full test suite on strix1 (latest: 158 passed, 0 failed, rc=0)
ssh strix1 'cd ~/halolive-0.2 && .venv/bin/pytest -q'

# 3. Restart StrixLive cleanly on strix1 (leaves halogen-18102 untouched)
ssh strix1 'pkill -f "[h]alolive\.engine\.server|[h]alolive\.gateway_launcher|[w]ebrtc_gateway|[r]un-strix\.sh" || true; sleep 2; cd ~/halolive-0.2 && nohup bash bin/run-strix.sh </dev/null >/tmp/strixlive.log 2>&1 &'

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

- **Latest Verified Scores on `strix1` (`amanda` · `56` live tools across `4` MCP servers):**
  - `bench62_v5`: **`102 / 112`** auto (**`81 / 88`** core `#1–#44` + **`21 / 24`** TTS pronunciation `A7–A18` Parakeet roundtrips, `0` forbidden calls, `0.16 ms` median speech normalization overhead); live barge-in **`3.1 ms`**, Kokoro turn **`98.2 ms`**, video **`198.5 ms`** chunk.
  - `benchmark_cua_models`: **`12 / 14`** (`halogen-qwen4-35b-a3b` · `432.2 ms` TTFT · `67.8 tok/s`) vs **`7 / 14`** (`unsloth/Muse-Glimmer-30B-GGUF:UD-Q4_K_XL` · `10.3–18.7 s`/turn).
  - `bench50_v4`: **`84 / 88`** auto · `4 / 6` live (peak `6 / 6` live, `85 / 88` baseline on `default`).
  - `bench50_v3`: **`78 / 88`** auto · `5 / 6` live (`80 / 88` / `6 / 6` peak).
  - `bench50_v2`: **`82 / 88`** (`39×2, 4×1, 1×0`).
  - `pytest -q`: **`158 passed in 25.30s` (`rc=0`)** on `strix1`.
1. **Live Visual & Voice Walkthrough on `http://localhost:8795`:** Open Express, Motion (v2 Active vs LTX Rollback comparison), Memory tab (fact edit/delete, search, `"Don't remember call"`, `"Summarize now"`), Engine Stack (`Tools` & `MCP`), C922 `⇄` mirror toggle, and subjectively check Amanda's `5.12 s` Chatterbox voice clone + `closure_boost=0.65` bilabial lip closures.
2. **Record Custom Consented Performer Clips on C922:** Record 3 natural takes per mood/gesture (`neutral`, `listening`, `thinking`, `happiness`, `gestures`, `personality`) into `~/.config/halolive/performances/` and batch-render Amanda's full variant bank in `.venv-liveportrait` so `wink`, `nod`, `smile`, and all mood idles rotate seamlessly with randomized repeat-avoidance, plus capture a cleaner 15–30 s solo voice sample when available.
