# Complete AMD Strix Halo Setup Guide

End-to-end instructions to build and run **StrixLive** on a single **AMD Strix Halo** machine (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, 128 GB unified LPDDR5x memory).

> **No model weights or personal persona portraits are included in this repository.** You download open-weight checkpoints locally into `weights/` and place any custom persona assets in `~/.config/halolive/entities/<slug>/`.

---

## 1. Hardware & OS Prerequisites

- **Hardware tested:** Bosgame M5 / AMD Ryzen AI Max+ 395 · Radeon 8060S (`gfx1151`, 40 CU) · 128 GB unified memory (`~116.4 GiB` GTT visible to Linux).
- **ROCm:** ROCm `10.2.0` (`amdgpu` kernel driver loaded, `/opt/rocm/bin/rocminfo` reports `gfx1151`).
- **System packages (Ubuntu / Debian):**

```bash
sudo apt-get update
sudo apt-get install -y \
  python3.12 python3.12-venv python3-dev build-essential git \
  ffmpeg libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev \
  libswscale-dev libswresample-dev pkg-config \
  v4l-utils alsa-utils ripgrep
```

> **Important (`gfx1151`):** Leave `HSA_OVERRIDE_GFX_VERSION` **unset**. Do **not** export `11.0.0` or `11.5.1` overrides; native `gfx1151` ROCm PyTorch wheels run directly on Strix Halo, and setting an override can break hipBLASLt / AOTriton kernels. `bin/run-strix.sh` unsets it automatically.

---

## 2. Clone & Install the ROCm Virtual Environment

```bash
git clone https://github.com/itrimble/strixlive.git
cd strixlive

PYTHON=python3.12 HALOLIVE_INSTALL_ROCM_TORCH=1 bash bin/install-strix.sh
source .venv/bin/activate
```

`bin/install-strix.sh` installs the pinned `gfx1151` ROCm PyTorch wheel (`torch[device-gfx1151]==2.15.0+rocm10.2.0` from AMD's `whl-next` index) alongside `kokoro==0.9.4`, `nemo_toolkit[asr]==3.0.0`, `numpy>=2`, and optional WebRTC/vision packages (`aiortc`, `av`, `pillow`, `silero-vad`, `onnxruntime`).

Verify the test suite (safe on CPU too):

```bash
.venv/bin/pytest -v
```

*(Should report `190 passed`.)*

---

## 3. Download Local Model Weights

All weights live under `weights/` (gitignored):

| Component | Default Model / Checkpoint | License | Expected Path / Auto-Download |
|---|---|---|---|
| **Face** | AvatarForcing (`taekyungi/avatar` / LivePortrait + DiT flow, NFE=12) + `wav2vec2-base-960h` | Check upstream repo | `weights/avatarforcing/` & `weights/avatarforcing/wav2vec2-base-960h/` |
| **Ears (ASR)** | `nvidia/parakeet-tdt-0.6b-v3` | CC-BY-4.0 | Auto-cached by NeMo/HF on first load or `weights/parakeet-tdt-0.6b-v3/` |
| **VAD** | Silero VAD (ONNX) + Pipecat Smart Turn v3.2 (`smart-turn-v3.2-cpu.onnx`, ~8 MB) | MIT / BSD-2 | `silero-vad` pip + `weights/smart-turn-v3/smart-turn-v3.2-cpu.onnx` |
| **Presence (Optional)** | MediaPipe `FaceLandmarker` (3.6 MB XNNPACK CPU, 478 landmarks + 52 ARKit blendshapes) | Apache-2.0 | `weights/mediapipe/face_landmarker.task` |
| **Voice (Default)** | `hexgrad/Kokoro-82M` (`0.9.4`) | Apache-2.0 | Auto-downloaded by `kokoro` on first warmup |
| **Voice (Optional)** | `ResembleAI/chatterbox-turbo` | MIT | `weights/chatterbox-turbo/` |
| **Voice (Optional)** | `Qwen/Qwen3-TTS-12Hz-0.6B-Base` (auto-falls back to `Qwen-Qwen3-TTS-12Hz-1.7B-Base`) | Apache-2.0 | `weights/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base/` or `~/models/media/Qwen-Qwen3-TTS-12Hz-1.7B-Base/` |
| **Motion (Optional)** | `Lightricks/LTX-Video` (`ltxv-2b-0.9.8-distilled`) | LTX Community | `weights/ltx-video/` |
| **Portrait Gen (Optional)** | `ZImagePipeline` (`z-image-turbo`) or `FluxPipeline` | Check upstream model license | Auto-detected from `~/models/media/z-image-turbo` or `HALOLIVE_IMAGE_GEN_DIR` |

Example download helper using `huggingface-cli` / `hf`:

```bash
source .venv/bin/activate
pip install -U "huggingface_hub[cli]"

# 1) Required Audio-Driven Face Encoder
hf download facebook/wav2vec2-base-960h --local-dir weights/avatarforcing/wav2vec2-base-960h

# 2) Optional Motion Forge (LTX-Video 0.9.8 distilled)
hf download Lightricks/LTX-Video --local-dir weights/ltx-video

# 3) Optional Zero-Shot Cloning TTS Backends
hf download ResembleAI/chatterbox-turbo --local-dir weights/chatterbox-turbo
hf download Qwen/Qwen3-TTS-12Hz-0.6B-Base --local-dir weights/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base
# 4) Optional v0.4 Realtime Presence CPU Weights (~12 MB total, 0% GPU)
mkdir -p weights/smart-turn-v3 weights/mediapipe
curl -fsSL -o weights/smart-turn-v3/smart-turn-v3.2-cpu.onnx "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx"
curl -fsSL -o weights/mediapipe/face_landmarker.task "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
```

---

## 4. Connect a Local LLM (`HALOLIVE_MIND_URL`)

StrixLive talks to **any OpenAI-compatible `/v1/chat/completions` server** that supports streaming (`stream: true`), multimodal vision snapshots, and OpenAI function/tool calling.

On `strix1`, we run a 35B MoE (`halogen-qwen4-35b-a3b`) inside a separate ROCm container on port `18102` (~`24.8 GiB` memory, `102–136 tok/s`, leaving `~85 GiB` free for StrixLive):

```bash
export HALOLIVE_MIND_URL=http://127.0.0.1:18102/v1
export HALOLIVE_MIND_MODEL=halogen-qwen4-35b-a3b
```

You can equally point `HALOLIVE_MIND_URL` at `llama-server`, `vLLM`, `LM Studio`, or `Ollama` (`http://127.0.0.1:11434/v1`).

---

## 4B. Optional AMD XDNA2 NPU Sidecar (3-Chip Hybrid Offload)

On AMD Strix Halo, FastFlowLM (`flm`) keeps two resident models on the 8-column XDNA2 NPU (`qwen3.5:2b` for async episodic memory summaries, proactive briefings, and optional vision + `whisper-v3:turbo` for 0%-iGPU standby ASR fallback) so background work never competes with `AvatarForcing`, `Chatterbox`, or the 35B LLM on the Radeon 8060S iGPU.

1. **Install XDNA2 runtime & raise memlock limit (Arch / Omarchy):**
   ```bash
   sudo mkdir -p /etc/security/limits.d
   sudo pacman -S --needed xrt xrt-plugin-amdxdna fastflowlm lemonade-server
   printf "* soft memlock unlimited\n* hard memlock unlimited\n" | sudo tee /etc/security/limits.d/99-amdxdna-memlock.conf
   ```
   *(Open a fresh login shell after editing `99-amdxdna-memlock.conf` so `ulimit -l` reports `unlimited`.)*

2. **Validate & pull the 2-context golden pair (`1.32 s` dual-model boot):**
   ```bash
   LD_LIBRARY_PATH=$HOME/opt/xdna-plugin/lib $HOME/opt/xdna-plugin/bin/flm validate
   LD_LIBRARY_PATH=$HOME/opt/xdna-plugin/lib $HOME/opt/xdna-plugin/bin/flm pull qwen3.5:2b
   LD_LIBRARY_PATH=$HOME/opt/xdna-plugin/lib $HOME/opt/xdna-plugin/bin/flm pull whisper-v3:turbo
   ```

3. **Start the NPU sidecar (`:13307`):**
   ```bash
   bash bin/run-npu-sidecar.sh
   ```
   StrixLive defaults to **Hybrid mode** (`vision_offload: "off"`, `memory_summaries: true`, `proactive_briefings: true`, `stt_mode: "auto"`): the NPU runs async summaries, briefings, and Whisper fallback while keeping fast `414 ms` camera vision and `133 ms` Parakeet STT on the iGPU. You can toggle any policy live in **Settings → Permissions → AMD XDNA2 NPU Offload**, and inspect call counts + `gpu_busy_pct` via `/v1/npu/status` and the **Engine → Stack** drawer.

4. **Reboot-safe systemd services (important `RLIMIT_MEMLOCK` note):**
   An unprivileged `systemd --user` manager often inherits an 8 MB hard `LimitMEMLOCK` cap and cannot raise it for `flm`. Run `strixlive.service` as a `--user` unit (with `loginctl enable-linger $USER`), and install `strixlive-npu.service` as a **system** unit with `LimitMEMLOCK=infinity`:
   ```bash
   sudo tee /etc/systemd/system/strixlive-npu.service >/dev/null <<'EOF'
   [Unit]
   Description=StrixLive AMD XDNA2 NPU Sidecar (FastFlowLM :13307)
   After=network-online.target

   [Service]
   Type=simple
   User=ian
   WorkingDirectory=/home/ian/halolive-0.2
   ExecStart=/usr/bin/bash /home/ian/halolive-0.2/bin/run-npu-sidecar.sh
   LimitMEMLOCK=infinity
   Restart=on-failure
   RestartSec=5

   [Install]
   WantedBy=multi-user.target
   EOF
   sudo systemctl daemon-reload && sudo systemctl enable --now strixlive-npu.service
   ```

---

## 5. Set Up Personas & Custom Portraits

StrixLive ships with no baked personal images. Put your base user profile at `~/.config/halolive/persona.md` and one or more avatar personas under `~/.config/halolive/entities/<slug>/`:

```text
~/.config/halolive/
├── persona.md                    # About YOU (name, location, preferences)
├── voice_ref.wav                 # Optional 5-10s cloning ref for default avatar
└── entities/
    └── amanda/
        ├── portrait.png          # 512x512 studio headshot (recommended)
        ├── persona.md            # Amanda's speaking style & instructions
        ├── kokoro_voice.txt      # Optional blend, e.g. af_heart:0.65+af_bella:0.35
        ├── tts.txt               # Optional per-entity TTS default (kokoro, chatterbox, qwen3)
        ├── voice_ref.wav         # Optional 5-10s WAV ref if using Chatterbox/Qwen3
        └── voice_ref.txt         # Matching transcript for Qwen3-TTS ICL mode (xvec=0)
```

**Portrait tips & live Studio creation tools:**
- Use a **512×512+** front-facing studio portrait with soft, even key lighting.
- Keep **shoulders and upper chest visible** (`15–20%` headroom above hair) against a clean neutral dark studio backdrop.
- **Closed mouth, relaxed slight neutral-warm expression, clear eyes** — avoid sunglasses, hats, harsh shadows, or hands near the face.
- **On-demand Portrait Gen & Voice Ref upload:** When `z-image-turbo` (or `HALOLIVE_IMAGE_GEN_DIR`) is present, Studio supports local portrait generation (`POST /v1/images/generations`, `0 GB` VRAM retained after each render), plus live custom `.wav` cloning reference uploads from the Engine drawer (`POST /v1/live/voice_ref`, auto-transcribed via Parakeet if `transcript` is omitted).

Saved durable persistent memory lives at `~/.local/share/halolive/memory.sqlite`, and the SQLite FTS5 project index lives under `~/.cache/halolive-sparklive/projects_fts.sqlite` (both cleanly outside the Git repo).

---

## 6. Configure USB Camera, Microphone & Remote Browser Tunnel

### Host USB Camera (e.g., Logitech C922 Pro Stream Webcam)

Plug your UVC webcam directly into a USB Type-A port on the Strix Halo host and verify:

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext | grep -A 8 MJPG
arecord -l
```

When `/dev/video0` exists, `HALOLIVE_LOCAL_CAM=auto` automatically serves a zero-reencode hardware MJPEG stream (`GET /v1/local/camera.mjpg` at **20–30 fps**, `~3.5%` CPU) inside the draggable/resizable PiP box and feeds AI vision every `1.5 s`. In the browser UI, open the **Engine** drawer tab (`⚙`) to:
- Switch **Video feed** between `Off`, any host V4L2 camera (`/dev/video0`, ...), or your client browser webcam.
- Switch **Mic feed** between browser WebRTC microphones (with hardware AEC) or any host ALSA capture device (`plughw:1,0`, `plughw:2,0`, ...).
- Switch **AI Vision** routing (`Auto`, `Host camera`, or `Browser camera`).
- Toggle **Mirror** (`⇄` in the PiP overlay or **Mirror** dropdown in Engine).

### Read-Only Projects Access

Point `HALOLIVE_PROJECTS_DIR` at your workspace root (defaults to `/mnt/nas/projects`, else `~/projects`):
- Automatically builds an incremental SQLite FTS5 index at `~/.cache/halolive-sparklive/projects_fts.sqlite` in the background (`~0.4–5 ms` search latency).
- Enforces strict path traversal blocking, read-only access, and denies dotfiles, `.env`, `.pem`/`.key`, `*secret*`, `*password*`, `*tax*`, and `weights/`.

### Audio & Video Test Lab, 21 Connectors, MCP Bridge & Companion

StrixLive exposes **49 built-in tools** (weather, local places, multi-engine web search across Brave/Exa/Tavily/Serper with automatic exhausted-quota skipping, **Notion** &amp; **Obsidian** knowledgebase read/search/capture, **Outlook** Graph mail &amp; calendar, Mac Companion Reminders/iMessage/Gmail proxy, YouTube/URL reader, `0x7f000001`-hardened SSRF blocks, persistent Memory v2, shared-folder RAG, Tutor Mode decks &amp; quizzes, worktree coding-agent launcher, Hugging Face &amp; GitHub lookups, approval-gated shell execution, avatar self-control, host telemetry, and countdown timers) plus **32 MCP tools** (`brave-search`, `cua-driver`, `shared-brain`, `fleet-machines`) — **81 tools total**.

Open **Settings** in the collapsible top dock for the sidebar control center (`Permissions`, `Audio & Video` with 17 V4L2 sliders + mic VU meter + speaker chime test, `Voice & Narration`, `Connectors` with 21 BYOK &amp; OAuth integrations, `Shared Folders`, `Tutor Mode`, `Coding Agents`) — it automatically refactors into touch-friendly bottom sheets on iOS &amp; Android browsers. Connect external MCP servers in `~/.config/halolive/mcp.json` (secrets placed cleanly in `~/.config/agent-keys/*.env` are loaded silently by `bin/run-strix.sh` and expanded via `${VAR_NAME}`):

```json
{
  "mcpServers": {
    "local-notes": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/path/to/notes"],
      "timeout_s": 4.0,
      "allow_tools": ["read_file", "search_files", "list_directory"],
      "allow_writes": false
    }
  }
}
```

- **Read-only by default:** Write/destructive tool names (`write*`, `delete*`, `update*`, `exec*`, etc.) are automatically blocked unless explicitly included in `allow_tools` without `allow_writes: false`.
- **Live Stack Readout:** Connected MCP servers and total tool counts automatically appear under **Tools** and **MCP** in `/health` and the browser **Engine** drawer.
- **Timers & Telemetry:** Countdown timers created via voice (`set_timer`) speak an alert through `/v1/live/speak` when finished, and `get_lab_status` reads bounded `amdgpu_top` / `rocm-smi` / `lab-gpu` snapshots without disturbing GPU workloads.

---

## 7. One-Command Launch & Browser Access

Start the engine (`:8791`) and gateway (`:8790`) together with all recommended `gfx1151` interrupt/thread settings (`OMP_WAIT_POLICY=PASSIVE`, `HSA_ENABLE_INTERRUPT=1`, keeping idle chip power around `21 W`):

```bash
MIND_URL=http://127.0.0.1:18102/v1 \
MIND_MODEL=halogen-qwen4-35b-a3b \
HALOLIVE_AVATAR_IMAGE=/path/to/your/portrait.png \
bash bin/run-strix.sh
```

Wait until you see `[gateway] http://0.0.0.0:8790`.

**From a MacBook / desktop over SSH or iPhone / Android via Tailscale HTTPS (required for browser WebRTC mic):**

```bash
ssh -N -L 8795:127.0.0.1:8790 -L 8791:127.0.0.1:8791 <your-strix-host>   # Open http://localhost:8795
bash bin/enable-tailscale-https.sh                                        # Serves https://<host>.ts.net -> :8790
```

*(Optional Mac Companion for Apple Reminders, iMessage, Gmail, and screen snapshots from Linux: `python3 bin/strixlive-companion.py` on macOS, paired in Settings → Connectors → Mac Companion.)*

### Key Tuning Environment Variables (`bin/run-strix.sh` Defaults)

| Variable | Default | Purpose |
|---|---|---|
| `HALOLIVE_AF_NFE` | `8` | Flow-matching steps per 10-frame video block (`61.0 FPS` / `163.9 ms` w/ `bf16`) |
| `HALOLIVE_AF_FLOW_DTYPE` | `bf16` | Half-precision DiT flow precision (`2.128 GB` peak alloc) |
| `HALOLIVE_AF_A_CFG` | `3.5` | Audio classifier-free guidance strength for crisp bilabial lip articulation |
| `HALOLIVE_AF_SHARPEN` | `0.12` | Lightweight in-GPU 3×3 unsharp mask after decode |
| `HALOLIVE_AF_CLOSURE_BOOST` | `0.65` | Acoustic pause &amp; pre-plosive closure boost for crisp mouth shut frames |
| `HALOLIVE_AF_INSET_JOINS` | `1` | DIS optical-flow gesture/mood boundary joins (`clip_joins.py`) |
| `HALOLIVE_AF_FLOW_ONSET` / `SETTLE` | `1` / `1` | Optical-flow speech onset (`inset_entry_join`) and speech-to-idle settle (`flow_bridge`) |
| `HALOLIVE_QWEN3_XVEC` | `0` | Use Qwen3-TTS ICL mode (`ROCBLAS_USE_HIPBLASLT=0` cut ICL latency `-14.4%` below `1.0×` RTF) |
| `HALOLIVE_TTS_TRIM_SILENCE` / `HALOLIVE_QWEN3_TRIM_SILENCE` | `1` | Trim leading/trailing dead air from cloned TTS speech without clipping |
| `HALOLIVE_NPU_URL` | `http://127.0.0.1:13307` | FastFlowLM XDNA2 NPU sidecar endpoint (graceful fallback if offline) |
| `HALOLIVE_NPU_LLM_MODEL` / `HALOLIVE_NPU_ASR_MODEL` | `qwen3.5:2b` / `whisper-v3:turbo` | Golden 2-context pair resident on XDNA2's 8 AIE2P columns |
| `HALOLIVE_NPU_PORT` / `HALOLIVE_NPU_PMODE` | `13307` / `performance` | Listen port & performance profile passed by `bin/run-npu-sidecar.sh` |

---

## 8. Run the Automated Benchmarks (`bench50_v2`, `v3`, `v4`)

With `run-strix.sh` running on the Strix Halo host:

```bash
source .venv/bin/activate

# Baseline regression suite (44 automated + 6 manual)
python -m halolive.eval.benchmark_50 --url http://127.0.0.1:8790 --engine-url http://127.0.0.1:8791 --suite auto --out ./bench50_v2

# Hard strict-constraint & tool-boundary suite (44 auto + 6 instrumented live)
python -m halolive.eval.benchmark_50_v3 --url http://127.0.0.1:8790 --engine-url http://127.0.0.1:8791 --suite full --out ./bench50_v3

# Full StrixLive integration suite (tools, SSRF, FTS5, personas, memory, VAD, acoustic pauses)
python -m halolive.eval.benchmark_50_v4 --url http://127.0.0.1:8790 --engine-url http://127.0.0.1:8791 --out ./bench50_v4

# Bench62 v5 + A7-A18 TTS pronunciation roundtrips (112 auto pts + live telemetry)
python -m halolive.eval.benchmark_62_v5 --url http://127.0.0.1:8790 --engine-url http://127.0.0.1:8791 --mode full --out ./bench62_v5

# CUA tool-calling model benchmark (e.g. halogen-qwen4-35b-a3b vs Muse-Glimmer-30B)
python -m halolive.eval.benchmark_cua_models --url http://127.0.0.1:18102/v1 --model halogen-qwen4-35b-a3b --out ./cua_bench.json
```

Results write to both Markdown and JSON reports with separated `TTFT`, `ASR`, `TTS` (with RTF), `barge_in_stop_ms`, `premature_commit`, and full tool-call traces.
