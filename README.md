# StrixLive — Local Real-Time AI Talking Avatar for AMD Strix Halo

Native single-box ROCm engine, WebRTC/WebSocket gateway, streaming voice/VAD cascade, tool-calling local LLM bridge, and forward-only gesture pipeline for **AMD Strix Halo** (`Ryzen AI Max+ 395 · Radeon 8060S · gfx1151`), built over the vendored Apache-2.0 [`SparkLive`](third_party/sparklive/) frontend and gateway.

<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="StrixLive hero banner showing AMD Strix Halo specs, 61.0 FPS AvatarForcing NFE=8 bf16, 89-161 ms Kokoro TTS, 81 active tools, 108/112 bench62_v5, 177/177 pytest, and 21 W idle power" width="100%">
  <br>
  <sub><em>Single-machine execution on <strong>Bosgame M5 Strix1</strong> (AMD Ryzen AI Max+ 395 · Radeon 8060S <code>gfx1151</code> · ROCm 10.2.0 · 116.4 GiB unified GTT). Running a 35B MoE LLM + AvatarForcing + TTS + Parakeet + LTX-Video concurrently uses <code>31.3 GiB</code> total, leaving <code>~85.1 GiB</code> free.</em></sub>
</p>

<p align="center">
  <a href="https://strixlive.remnantsecurity.com/"><strong>Live Project Site</strong></a> ·
  <a href="docs/STRIX_HALO_SETUP.md"><strong>Complete Strix Halo Setup Guide</strong></a> ·
  <a href="HANDOFF.md"><strong>Engineering Handoff &amp; Resume Guide</strong></a> ·
  <a href="#live-video-examples-rendered-on-strix1"><strong>Live Video Examples</strong></a> ·
  <a href="#studio-interface"><strong>Studio UI</strong></a> ·
  <a href="#comparable-software-comparison"><strong>Comparable Software Comparison</strong></a> ·
  <a href="#measured-benchmarks-on-strix1"><strong>Benchmarks (v2 / v3 / v4)</strong></a> ·
  <a href="#repository-layout"><strong>Repository Layout</strong></a>
</p>

> **No model weights or personal images are included in this repository.**
> StrixLive intentionally keeps checkpoints (`weights/`), personal portraits, SQLite caches, and memory files outside Git. Follow [docs/STRIX_HALO_SETUP.md](docs/STRIX_HALO_SETUP.md) to populate local open-weight models and custom personas cleanly. Note also that ROCm integration metrics in this repo keep `amd_verified: false` inside server health flags unless explicitly benchmarked by your own local harness.

---

## Live Video Examples (Rendered on `strix1`)

Every clip below was generated end-to-end on a **single AMD Strix Halo machine (`strix1`)** with zero cloud GPUs—combining StrixLive's **Kokoro-82M** TTS, **AvatarForcing (`NFE=12`, 25 fps)** talking head, and **Motion Forge v2 (`LivePortrait` Human + Animal ROCm)** over synthetic original studio portraits *(click **Watch MP4 with audio** on any card for the full 512×512 AAC-muxed video)*:

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/demos/90s-rock-frontman.mp4">
        <img src="docs/assets/demos/90s-rock-frontman.gif" alt="90s Rock Frontman speaking demo rendered with AvatarForcing and Kokoro-82M on strix1" width="256">
      </a>
      <br>
      <strong>90s Rock Frontman</strong> · <a href="docs/assets/demos/90s-rock-frontman.mp4">Watch MP4 with audio (11.6 s, 1.4 MB)</a>
      <br>
      <sub><code>AvatarForcing</code> (NFE=12) + <code>Kokoro-82M</code> (<code>bm_george</code>) — expressive jaw, sunglasses reflection &amp; full-face lip sync on a synthetic 90s arena-rock character.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/demos/orange-alley-cat.mp4">
        <img src="docs/assets/demos/orange-alley-cat.gif" alt="Orange Alley Cat stylized animal avatar animated with LivePortrait Animal and Kokoro-82M on strix1" width="256">
      </a>
      <br>
      <strong>Orange Alley Cat (Stylized Animal)</strong> · <a href="docs/assets/demos/orange-alley-cat.mp4">Watch MP4 with audio (9.6 s, 1.6 MB)</a>
      <br>
      <sub><code>LivePortraitWrapperAnimal</code> (<code>fp32</code> ROCm) + <code>Kokoro-82M</code> (<code>am_puck</code>) — genuine feline jaw/fang articulation, winking, and whisker preservation on an original ginger tabby.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/demos/declaration-of-independence.mp4">
        <img src="docs/assets/demos/declaration-of-independence.gif" alt="Elder gentleman reciting the Declaration of Independence with AvatarForcing and Kokoro-82M on strix1" width="256">
      </a>
      <br>
      <strong>Declaration of Independence Recital</strong> · <a href="docs/assets/demos/declaration-of-independence.mp4">Watch MP4 with audio (14.8 s, 949 KB)</a>
      <br>
      <sub><code>AvatarForcing</code> (NFE=12) + <code>Kokoro-82M</code> (<code>bm_lewis</code>) — 14.8 s sustained multi-clause recitation with natural blinks, identity lock, and zero drift.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/demos/expressions-moods-showcase.mp4">
        <img src="docs/assets/demos/expressions-moods-showcase.gif" alt="Young man cycling live speech into LivePortrait expressions and moods on strix1" width="256">
      </a>
      <br>
      <strong>Live Speech + Expressions &amp; Moods</strong> · <a href="docs/assets/demos/expressions-moods-showcase.mp4">Watch MP4 with audio (20.0 s, 1.3 MB)</a>
      <br>
      <sub><strong>Speech</strong> (<code>AvatarForcing</code> + <code>am_michael</code>) flowing into <strong>Motion Forge v2</strong> (<code>LivePortrait ROCm fp16</code>): <em>Wink</em>, <em>Nod</em>, <em>Head Shake</em>, <em>Smile</em>, <em>Curious</em>, <em>Thoughtful</em>, and <em>Calm Presence</em>.</sub>
    </td>
  </tr>
</table>

---

## Studio Interface

Captured locally against an isolated synthetic demo workspace (`strix1` · `gfx1151`):

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-lobby.png">
        <img src="docs/assets/ui/ui-lobby.png" alt="StrixLive Studio avatar lobby" width="100%">
      </a>
      <br>
      <strong>Avatar Lobby &amp; Persona Launcher</strong>
      <br>
      <sub>One-click persona switching with per-avatar voices, minds, and motion banks.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-live-call.png">
        <img src="docs/assets/ui/ui-live-call.png" alt="StrixLive live WebRTC call view with Express drawer and synced captions" width="100%">
      </a>
      <br>
      <strong>Live Call Stage &amp; Express Controls</strong>
      <br>
      <sub>Real-time WebRTC stage, speaker-synced closed captions, mood pills, and one-shot gestures.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-engine-stack.png">
        <img src="docs/assets/ui/ui-engine-stack.png" alt="StrixLive Engine tab showing live Stack telemetry" width="100%">
      </a>
      <br>
      <strong>Engine Drawer &amp; Live <code>STACK</code> Readout</strong>
      <br>
      <sub>Real-time GPU device telemetry, chunk cadence, active TTS/ASR/LLM stack, and connected MCP tools.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-memory-tab.png">
        <img src="docs/assets/ui/ui-memory-tab.png" alt="StrixLive Memory v2 drawer with hybrid FTS5 and semantic retrieval" width="100%">
      </a>
      <br>
      <strong>Persistent Memory v2 &amp; Privacy Controls</strong>
      <br>
      <sub>Hybrid SQLite FTS5 + <code>embeddinggemma-2</code> retrieval, editable facts, episodes, and privacy toggles.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-access-settings.png">
        <img src="docs/assets/ui/ui-access-settings.png" alt="StrixLive Settings and Permissions Control Center" width="100%">
      </a>
      <br>
      <strong>Settings &amp; Safety Gate Controls</strong>
      <br>
      <sub>Collapsible sidebar, 10 tool/execution toggles, Full Bash safety gate, and <em>Approve Once / Deny</em> prompts.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-connectors.png">
        <img src="docs/assets/ui/ui-connectors.png" alt="StrixLive 21-Connector Hub with BYOK keys, Notion, Obsidian, Outlook, and search toggles" width="100%">
      </a>
      <br>
      <strong>21-Connector Hub &amp; BYOK Key Vault</strong>
      <br>
      <sub>Outlook OAuth, native Notion &amp; Obsidian hooks, Mac Companion, GitHub, Hugging Face, and Brave/Exa/Tavily/Serper keys.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-av-lab.png">
        <img src="docs/assets/ui/ui-av-lab.png" alt="StrixLive Zoom-style Audio and Video test lab with 17 V4L2 camera sliders and 24-bar mic VU meter" width="100%">
      </a>
      <br>
      <strong>Zoom-Style Audio &amp; Video Lab</strong>
      <br>
      <sub>Live V4L2 camera stage, 17 Logitech C922 Image/Lighting/Lens hardware sliders, 24-bar mic VU test, and speaker chime.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-mobile-showcase.png">
        <img src="docs/assets/ui/ui-mobile-showcase.png" alt="StrixLive touch-adaptive mobile UI on iPhone and Android across Home, Settings, and Live Call Drawer" width="100%">
      </a>
      <br>
      <strong>Touch-Adaptive Mobile UI (iOS &amp; Android)</strong>
      <br>
      <sub>Auto-refactors into edge-to-edge bottom sheets, snap carousels, compact headers, floating PiP controls, and keyboard-aware input.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-tutor-stage.png">
        <img src="docs/assets/ui/ui-tutor-stage.png" alt="StrixLive Split-Stage Tutor lesson slide card alongside avatar" width="100%">
      </a>
      <br>
      <strong>Tutor Slides &amp; Plain-English Split Stage</strong>
      <br>
      <sub>Subject decks, quizzes, git diffs, and error breakdowns displayed on stage while narrated aloud cleanly.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-presence-settings.png">
        <img src="docs/assets/ui/ui-presence-settings.png" alt="StrixLive v0.4 Realtime Presence and Duplex Settings tab with 4-card live telemetry, 294 ms streaming voice, WebGL CAS slider, and Hangout mode" width="100%">
      </a>
      <br>
      <strong>Realtime Presence &amp; Duplex Control Center (v0.4)</strong>
      <br>
      <sub>Live 4-card telemetry (<code>294 ms</code> streaming voice, Reactive Listen, Smart Turn v3.2, MediaPipe gaze), WebGL CAS sharpness slider, living studio lighting, and one-click <code>Cascade / Hangout</code> mode switching.</sub>
    </td>
  </tr>
</table>

---

## Architecture & Key Capabilities

<p align="center">
  <img src="docs/assets/architecture.svg" alt="StrixLive single-box architecture diagram spanning WebRTC/C922 capture, Silero VAD + IncompleteTurnMerger, Parakeet ASR, 35B MoE + SQLite FTS5 tools, Kokoro/Chatterbox TTS with acoustic pause splicing, AvatarForcing 51 FPS + LTX-Video gestures, and WebRTC output" width="100%">
  <br>
  <sub><em>End-to-end single-box Strix Halo dataflow. All extensions live cleanly in <code>halolive/</code> and <code>bin/</code> while leaving upstream <code>third_party/sparklive/</code> unmodified (enforced by <code>tests/test_repo_contract.py</code>).</em></sub>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <h3>Real-Time Face, Gestures &amp; Audio</h3>
      <ul>
        <li><strong>61.0 FPS Face Synthesis &amp; Tuned Lip Sync:</strong> <code>AvatarForcing</code> (<strong><code>NFE=8 bf16</code></strong> default, <code>HALOLIVE_AF_A_CFG=3.5</code>, <code>HALOLIVE_AF_SHARPEN=0.12</code>, <code>closure_boost=0.65</code>) renders 512×512@25 fps 10-frame chunks in <strong><code>163.9 ms</code> (<code>61.01 FPS</code>, <code>2.128 GB</code>)</strong>—nearly <strong>2× faster</strong> than MuseTalk v1.5 (<code>31.17 FPS</code>, <code>3.256 GB</code>) while driving full head motion and blinking—with pink-noise speech tails, pause-gated RoPE reanchoring, and DIS optical-flow transitions cutting abrupt &gt;20 px jumps from <code>52</code> to <code>0</code> offline.</li>
        <li><strong>Motion Forge v2 (LivePortrait + LTX-Video + On-Demand Portrait Gen):</strong> Generates pose-matched, identity-locked gestures (<code>wink</code>, <code>nod</code>, <code>head-shake</code>, <code>smile</code>, <code>laugh</code>) via isolated <code>LivePortrait ROCm fp16</code> or <code>ltxv-2b-0.9.8-distilled</code> with side-by-side <strong>Compare / Use take</strong> controls, plus isolated subprocess portrait synthesis (<code>ZImagePipeline</code> / <code>FluxPipeline</code>) via <code>/v1/images/generations</code>.</li>
        <li><strong>Pluggable TTS, ROCm Tuning &amp; 24/24 Normalizer:</strong> Ships <strong>Kokoro-82M</strong> default (<code>92–161 ms</code>, <code>0.032× RTF</code>), per-persona <code>tts.txt</code> routing to <strong>Chatterbox Turbo 350M</strong> (<code>2,062 ms</code>, <code>0.561× RTF</code>) or <strong>Qwen3-TTS-12Hz-0.6B-Base</strong> (worker enforces <code>ROCBLAS_USE_HIPBLASLT=0</code>, cutting ICL latency <strong>14.4%</strong> down to <code>0.936× RTF</code>), <strong>24/24 (100%)</strong> A7–A18 <code>speech_norm.py</code> (<code>0.13 ms</code> median), live <code>/v1/live/voice_ref</code> upload, and speaker-synced captions.</li>
        <li><strong>Zoom-Style A/V Lab, Touch Mobile UI &amp; Tailscale HTTPS:</strong> Always-on C922 MJPEG (<code>20.3 fps</code>, <code>3.5%</code> CPU), <strong>17 V4L2 camera sliders</strong> + Web Audio mic VU test, auto-adapting iOS/Android bottom-sheet UI (<code>halolive/ui/</code>), Silero VAD + Parakeet (<strong>2.9 ms</strong> barge-in), VBD Voice + <code>bin/enable-tailscale-https.sh</code>.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>81-Tool Hub, 21 Connectors, Tutor &amp; Worktree Agents</h3>
      <ul>
        <li><strong>35B MoE Mind &amp; Modular 81-Tool Hub:</strong> Streams <code>halogen-qwen4-35b-a3b</code> (<strong><code>102–136 tok/s</code></strong>, <strong><code>12/14</code></strong> CUA score vs <code>Muse-Glimmer-30B</code> <code>7/14</code>) across <strong>49 built-in + 32 MCP tools</strong> organized in <code>halolive/mind/tools/</code> (10 focused modules): Brave Search MCP, Exa, Tavily, Serper (auto-skipping quota-exhausted keys), <code>Cua Driver MCP</code>, <code>shared-brain</code> (6), and <code>fleet-machines</code> (4).</li>
        <li><strong>21 Connectors, Native Notion &amp; Obsidian, BYOK Vault:</strong> Redesigned Settings control center supporting encrypted inline BYOK API keys, native <strong>Notion</strong> &amp; <strong>Obsidian</strong> knowledgebase hooks (<code>6</code> tools), Microsoft <strong>Outlook Graph</strong> OAuth, Mac Companion (<code>bin/strixlive-companion.py</code>), and explicit <strong>Full Bash Access</strong> safety warnings + <em>Approve Once / Deny</em> gates.</li>
        <li><strong>Tutor Mode, Worktree Dispatcher &amp; Memory v2:</strong> Any-subject <strong>Tutor Mode</strong> (<code>tutor.sqlite</code> decks + quizzes) with split-stage cards, isolated <code>git worktree</code> Claude Code / Codex dispatcher, user-shared FTS5 RAG folders, and <strong>Memory v2</strong> (<code>EmbeddingGemma-2 768d</code> CPU at <code>87.0 ms</code>).</li>
        <li><strong>Live Hostname, Latency, NPU Telemetry &amp; Dynamic Stack UI:</strong> Collapsible top-bar telemetry pill (<code>strix1 · 156 ms chunk</code>), live <code>gpu_busy_pct</code>, and Engine drawer <strong>Stack</strong> readout showing live XDNA2 NPU call counts and latency via <code>/v1/npu/status</code>.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Performance Gains & Benchmarks on `strix1`

<p align="center">
  <img src="docs/assets/avatar-benchmark-card.png" alt="StrixLive Avatar Benchmark card measured on AMD Strix Halo showing Studio Speech (61 FPS, 163.9 ms, 105/112 bench62_v5), CUA &amp; Voice Shootout (61 FPS, 92 ms Kokoro, 12/14 CUA), Motion + DIS Flow (25 FPS, 131 ms DIS join, 0 Jumps), and Animal + Portrait Gen (25 FPS, 74.3 s Z-Image-Turbo, 170/170 pytest)" width="100%">
  <br>
  <sub><strong>StrixLive Avatar Benchmark Summary</strong> — Visual pipeline scorecard rendered directly from measured <code>strix1</code> &amp; <code>strix2</code> evaluation runs (<a href="https://strixlive.remnantsecurity.com/">interactive version on the live site</a>).</sub>
</p>

<p align="center">
  <img src="docs/assets/benchmark-video-tts.svg" alt="Dec 19 Video Renderer and Voice TTS Shootout: AvatarForcing NFE=8 bf16 (61.0 FPS) vs MuseTalk v1.5 (31.2 FPS) vs SoulX-FlashHead Pro (2.26 FPS), plus Kokoro, Chatterbox, and Qwen3-TTS HIPBLASLT=0 tuning" width="100%">
  <br>
  <sub><strong>Dec 19 Video &amp; Voice Shootout (<code>halolive/eval/benchmark_video_shootout.py</code>)</strong> — Full head-to-head shootout report at <a href="docs/benchmarks/2026-12-19-architecture-shootout.md">docs/benchmarks/2026-12-19-architecture-shootout.md</a>.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/benchmark-latency.svg" alt="Measured StrixLive component gains: AvatarForcing NFE=8 bf16 61.0 FPS vs MuseTalk v1.5 31.2 FPS vs FlashHead Pro 2.26 FPS, Kokoro 92-161 ms, FTS5 0.4-5 ms, 21 W idle" width="100%">
      <br>
      <sub><strong>Measured Component Performance</strong> — Interrupt-driven ROCm execution, NFE=8 bf16 video, sub-ms speech norm, and SQLite FTS5 indexing.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/benchmark-suites.svg" alt="StrixLive evaluation scores across bench50_v2 (82/88), bench50_v3 (78/88, 5/6 live), bench50_v4 (84/88, 4/6 live), and bench62_v5 (105/112, 24/24 TTS)" width="100%">
      <br>
      <sub><strong>End-to-End Evaluation Progression</strong> — <code>bench62_v5</code> reaches <code>105 / 112</code> with <strong>24 / 24 (100%)</strong> A7–A18 TTS pronunciation roundtrips and <code>170 / 170</code> pytest passing.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/benchmark-cua-models.svg" alt="Head-to-head CUA benchmark on strix1: halogen-qwen4-35b-a3b (12/14, 432ms TTFT, 67.8 tok/s) vs Muse-Glimmer-30B-UD-Q4_K_XL (7/14, 10.3-18.7s)" width="100%">
  <br>
  <sub><strong>CUA Model Head-to-Head on <code>strix1</code></strong> — Evaluating Cua Driver MCP accuracy and turn speed between resident <code>halogen-qwen4-35b-a3b</code> (MoE) and <code>unsloth/Muse-Glimmer-30B-GGUF:UD-Q4_K_XL</code> (dense 30B GGUF).</sub>
</p>

### 3-Chip AMD XDNA2 NPU Hybrid Offload (Dec 21–22, 2026)

StrixLive splits one 128 GB AMD Strix Halo workstation across **Radeon 8060S iGPU**, **Zen 5 CPU**, and **XDNA2 NPU** (`FastFlowLM` running `qwen3.5:2b` + `whisper-v3:turbo`, **`1.32 s`** dual-model boot). **Hybrid mode (`vision_offload: "off"`) is the default**: async episodic summaries, proactive briefings, and standby Whisper fallback move to the NPU while fast camera vision (`356–414 ms`), `Parakeet-TDT-0.6B` STT (`133–147 ms`), and `EmbeddingGemma 2` RAG (`30.5 ms` CPU) stay on CPU/iGPU. Full report &amp; raw telemetry: [`docs/benchmarks/2026-12-21-xdna2-npu-soak.md`](docs/benchmarks/2026-12-21-xdna2-npu-soak.md).

<p align="center">
  <img src="docs/assets/architecture-3chip.svg" alt="StrixLive 3-Chip Architecture on AMD Strix Halo: Radeon 8060S iGPU, Zen 5 CPU, and XDNA2 NPU via FastFlowLM" width="100%">
</p>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/benchmark-npu-soak.svg" alt="3-mode 45s concurrent soak comparing iGPU-Only vs Full NPU vs Hybrid: 9.1 ms TTFT, 61.6 FPS AvatarForcing, 2,079 ms Chatterbox TTS, 0.0% >=95% GPU saturation" width="100%">
      <br>
      <sub><strong>45s Concurrent Soak (<code>iGPU-Only</code> vs <code>Full NPU</code> vs <code>Hybrid</code>)</strong> — <strong>10.8× faster</strong> median 35B TTFT, <strong>31.4× tighter p95</strong>, <strong>+25.7% FPS</strong>, and <strong>0.0%</strong> GPU saturation.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/benchmark-npu-split.svg" alt="Workload placement across CPU, iGPU, and XDNA2 NPU: CPU embeddings 5.7x-31.3x faster, Parakeet 8.8x faster, iGPU vision 4.6x faster, NPU 1.32s boot & 0% active GPU" width="100%">
      <br>
      <sub><strong>Know What NOT to Move to an NPU</strong> — Keep short bursts on CPU/iGPU and spend XDNA2's 2 slots on zero-GPU sidecars.</sub>
    </td>
  </tr>
</table>

### StrixLive v0.4 — 7-Pillar Realtime Presence & Duplex Stack (Dec 23, 2026)

StrixLive v0.4 adds seven zero-contention realtime presence upgrades measured directly on `strix1` ([full benchmark report](docs/benchmarks/2026-12-23-v04-presence-benchmarks.md)):

1. **AvatarForcing Native Reactive Listening (`halolive/video/avatarforcing.py`):** Drives live nods, smiles, and listener attention from incoming user audio (`user_wa`) + optional camera motion (`user_motion`) via 2-branch CFG (`0 GB` extra VRAM) at **`64.61 FPS`** (`154.8 ms` / 10f block, `61.6 FPS` end-to-end).
2. **Pipecat Smart Turn v3.2 CPU ONNX (`halolive/turn_detector.py`):** ~8 MB INT8 ONNX model (`smart-turn-v3.2-cpu.onnx`) running in **`19.17 ms` median** on 4 Zen 5 CPU threads (`0%` GPU, concurrent with STT = `0 ms` added latency; `0.9901` complete mean prob vs `0.0199`/`0.0206` mid-sentence cuts).
3. **True Token-Chunk Streaming Voice Cloning (`halolive/engine/chatterbox_voice.py`):** Streams `Chatterbox Turbo` T3 tokens directly into 2-step S3Gen chunks with 14 ms cosine crossfade + instant mid-stream barge-in, cutting live Amanda TTFA from **`3,176.6 ms`** down to **`389.6 ms` median (`294.9 ms` warm) — `8.15× faster`** (`7.475 s` audio across `8` chunks at `0.518 RTF`), plus 0 ms tool-wait visual micro-cues.
4. **Continuous CPU Visual Presence + Event-Driven XDNA2 NPU Glances (`halolive/video/presence_tracker.py`):** `MediaPipe FaceLandmarker` (3.6 MB XNNPACK CPU, **`11.83 ms` median**, `0%` iGPU) tracks 478 landmarks, 3D head pose yaw/pitch, ARKit smile blendshapes (`0.534`), and nod/shake gestures while triggering async `qwen3.5:2b` NPU ambient scene glances only on arrival or scene change.
5. **CPU Acoustic Prosody + Active Backchanneling + Studio Audio Polish (`halolive/engine/prosody.py`, `tts.py`):** **`2.43 ms` median CPU** vocal energy/pitch/cadence analyzer feeds tone hints (`excited`/`laughing`/`quiet`/`rushed`) into 35B, triggers non-interrupting listening nods on long incomplete pauses, and levels speech with soft-knee RMS normalization + `-54 dBFS` room-tone continuity.
6. **Client-Side WebGL CAS Sharpening & Living Studio Backdrop (`halolive/ui/modules/08_visual_enhance.js`):** Browser-side 5-tap Contrast-Adaptive Sharpening shader + warm studio grade + time-of-day ambient lighting (`0%` server GPU, leaving `third_party/sparklive/` untouched).
7. **Optional Hangout / Omni Full-Duplex Mode + 3DGS Bridge (`halolive/s2s/duplex_router.py`, `halolive/video/gs3d_bridge.py`):** Live `Cascade (81 tools) ↔ Hangout (low-latency banter) ↔ Omni S2S` brain switcher in Settings plus a pluggable `VideoBlockRunner` bridge (`/v1/video/backends`) for external 3DGS talking-head renderers.

### Measured Benchmarks on `strix1` &amp; `strix2`

All figures below were measured directly on **Bosgame M5 (`strix1` / `strix2`)** running `halogen-qwen4-35b-a3b` + `StrixLive` (`HALOLIVE_AF_NFE=8`, `bf16` flow default; `amd_verified: false`):

| Subsystem | Model / Path | Measured Performance | Unified Memory Footprint |
|---|---|---|---|
| **Face Engine** | `AvatarForcing` (**`NFE=8, bf16`** default + Reactive Listening) | **`61.01 FPS`** speech · **`64.61 FPS`** reactive listen (`user_wa`+`user_motion`, `0 GB` extra) · `MuseTalk bs=8`: `31.17 FPS` | **`2.128 GB`** peak alloc (vs `3.256 GB` MuseTalk `bs=8`) |
| **Voice TTS (Default)** | `Kokoro-82M` (`0.9.4`, blended voice) + `speech_norm.py` | **`92.2–161.3 ms`** (`0.032× RTF`) · **`0.13 ms`** A7–A18 norm | **24 / 24 (100%)** Parakeet roundtrips |
| **Voice TTS (Cloning)** | `Chatterbox Turbo 350M` (**Streaming**) / `Qwen3-TTS-12Hz-0.6B-Base` | Chatterbox stream **`389.6 ms` TTFA (`294.9 ms` warm, `8.15×` faster, `0.518 RTF`)** · Qwen3-0.6B ICL **`4,338 ms` (`-14.4%` w/ `HIPBLASLT=0`)** | Soft-knee RMS leveling + room tone |
| **Ears (ASR + Turn + Prosody)** | `Parakeet-TDT-0.6B-v3` + `Silero ONNX` + `Smart Turn v3.2` + `Prosody` | **`78.9–162.9 ms`** ASR · **`19.17 ms`** Smart Turn CPU · **`2.43 ms`** prosody CPU · **`2.9 ms`** barge-in | `0%` GPU for Smart Turn &amp; prosody |
| **Visual Presence &amp; Gaze** | `MediaPipe FaceLandmarker` (CPU XNNPACK) + NPU `qwen3.5:2b` glance | **`11.83 ms` median CPU** (`478` landmarks, 52 ARKit blendshapes, 3D yaw/pitch) + event-triggered NPU glance | `3.6 MB` CPU · `0%` iGPU |
| **Local LLM &amp; 81 Tools** | `halogen-qwen4-35b-a3b` + `halolive/mind/tools/` + 21 Connectors | **`102–136 tok/s`** · **`12 / 14` CUA** · **49 built-in + 32 MCP tools** (4 servers) | `24.8 GiB` (separate container) |
| **Projects Search** | SQLite FTS5 (`5,453` docs, `325` repos) | **`0.4–5.0 ms`** (vs. `8,528 ms` SMB tree walk) | `85 MB` disk cache |
| **Memory Embeddings** | `EmbeddingGemma-2` (CPU `bfloat16`, `768d`) + `SQLite FTS5` | **`30.5–35.2 ms`** encode · **`87.0 ms`** warm recall (**`5.7×–31.3×`** vs NPU) | CPU RAM only |
| **XDNA2 NPU Sidecar (Hybrid)** | `FastFlowLM` (`qwen3.5:2b` + `whisper-v3:turbo`, default `vision_offload: "off"`) | **`1.32 s`** boot · **`9.1 ms`** 35B TTFT · **`61.6 FPS`** (45s soak) · **`60.3 FPS`** / **`0`** errs / **`+3.74%`** RSS (180s endurance) | `3.8–5.3 GB` RSS · **`0.0–0.7%`** `>=95%` GPU |
| **Transition Continuity** | DIS Optical Flow (`inset_joins`, `inset_entry_join`, `flow_bridge`) | **`131 ms`** median CPU join · **`0`** &gt;20 px jumps offline | Inside engine proc · RoPE reanchor |
| **Test Suite** | `pytest` unit, contract, tool, A/V, memory, motion, NPU &amp; v0.4 presence audits (`strix1`) | **`190 / 190` passing** (`0` failures, `0` skipped, `rc=0`) | CI / local verification |
| **Motion Forge v2 &amp; Portrait Gen** | `LivePortrait` (`ROCm fp16`) + `ZImagePipeline` subprocess | **`12.3–22.5 s`** offline clip · **`74.3 s`** portrait (`768×768`) | Isolated venvs · **`0 GB` VRAM** kept |
| **USB Camera &amp; A/V Lab** | Logitech C922 `/dev/video0` MJPEG + 17 V4L2 controls | **`20.3 fps`** live stream (`3.5%` gateway CPU) | Zero-copy passthrough |
| **Idle Chip Draw** | `HSA_ENABLE_INTERRUPT=1` + 0%-GPU idle cache | **`21 W`** whole-chip (`49–53°C` GPU edge, **`85.1 GiB` free**) | `31.3 GiB` total / `116.4 GiB` |

### Evaluation Suites (`v2` · `v3` · `v4` · `bench62_v5` · Shootouts)

We track five reproducible harnesses under [`halolive/eval/`](halolive/eval/) plus [`docs/benchmarks/2026-12-19-architecture-shootout.md`](docs/benchmarks/2026-12-19-architecture-shootout.md):

| Suite | Focus | Automated Score | Key Live &amp; Telemetry Highlights |
|---|---|---|---|
| [`benchmark_50.py`](halolive/eval/benchmark_50.py) (`bench50_v2`) | Baseline accuracy, Parakeet ASR, Kokoro RTF, barge-in, session recall | **`82 / 88`** *(peak `83/88`)* | Barge-in stop **`1.0–2.0 ms`**; Parakeet 5/5 technical names &amp; Spanish switch pass. |
| [`benchmark_50_v3.py`](halolive/eval/benchmark_50_v3.py) (`bench50_v3`) | Strict component isolation, formatting, multi-step state swaps, forbidden-tool enforcement (`= 0`) | **`78 / 88`** auto · **`5 / 6`** live | `#16`–`#23`, `#25`–`#44` score `2/2`; live `#45`, `#47`–`#50` (`2.1ms` stop) pass. |
| [`benchmark_50_v4.py`](halolive/eval/benchmark_50_v4.py) (`bench50_v4`) | Full StrixLive stack: Live Weather, YouTube/Web, FTS5, SSRF/secret blocks, personas, memory | **`84 / 88`** auto · **`4 / 6`** live *(peak `6/6`)* | Prose cleaner strips markdown cleanly; quoted prompt injection blocked; memory recall passes. |
| [`benchmark_62_v5.py`](halolive/eval/benchmark_62_v5.py) (`bench62_v5`) | Strict v5 reasoning (`#7` `5:20 PM`), `0x7f000001` hex SSRF, worktree intent, + **A7–A18 TTS Pronunciation** | **`108 / 112`** auto (`84/88` core + **`24/24` TTS**) · `0` forbidden calls | `speech_norm.py` **`0.15 ms`** median (`100%` A7–A18); live barge-in **`4.1 ms`**, Kokoro **`89.0 ms`**, video **`156.5 ms`**. |
| [`benchmark_video_shootout.py`](halolive/eval/benchmark_video_shootout.py) &amp; [`benchmark_cua_models.py`](halolive/eval/benchmark_cua_models.py) | AvatarForcing vs MuseTalk v1.5 vs FlashHead; Qwen3-TTS `HIPBLASLT=0/1`; `35B MoE` vs `Muse-Glimmer-30B` CUA | **`61.0 FPS`** vs **`31.2 FPS`** · **`12 / 14` CUA** vs `7/14` | `NFE=8 bf16` gains **+24.1% FPS** over `NFE=12 fp32`; `HIPBLASLT=0` speeds Qwen3 **14.4%**; `halogen` `432 ms` TTFT vs `10–19 s` dense 30B. |

---

## Comparable Software Comparison

How **StrixLive** compares against alternative local and cloud talking-avatar stacks:

| System | Target Hardware | Privacy / Local | Real-Time Face FPS | Typical Voice TTS Latency | Barge-In / VAD | Built-In Agent Tools & Local Search | License |
|---|---|---|---|---|---|---|---|
| **StrixLive (This Repo)** | **1× AMD Strix Halo** (128 GB unified, ROCm 10.2) | **100% local** (no cloud GPU) | **61.0 FPS gen → 25 fps stream** (`AvatarForcing` NFE=8 bf16) | **`92–161 ms`** (Kokoro + `0.13 ms` Norm, **24/24** A7–A18; Chatterbox/Qwen3) | Silero ONNX + echo-guard + **`2.9 ms`** flush + VBD bridge | Yes — **81 tools** (49 built-in + 32 MCP), **21 Connectors**, Zoom A/V Lab, Touch Mobile UI | Apache-2.0 *(weights separate)* |
| **SparkLive / Glitter** *(upstream)* | NVIDIA DGX Spark / CUDA TensorRT | Local on NVIDIA GPU | `25 fps` target (`Glitter` TensorRT) | Local NVIDIA TRT stack | `EnergyVAD` + WebRTC AEC | Base HTTP/LLM bridge (no FTS5 / USB MJPEG switcher) | Apache-2.0 |
| **MuseTalk v1.5** | Discrete NVIDIA CUDA / ROCm (`fp16_bs8`) | Local | `31.2 FPS` (`256×256` crop) on `strix1` | External TTS required | External | None | MIT |
| **SoulX-FlashHead** | Discrete NVIDIA CUDA (`>=24 GB` VRAM) / ROCm | Local | `2.26 FPS` on `strix1` (Pro); Lite requires tuning | External TTS required | External | None | Apache-2.0 / OpenRAIL |
| **LiveTalking** (`lipku/LiveTalking`) | NVIDIA CUDA GPUs (`Wav2Lip` / `ER-NeRF` / `MuseTalk`) | Local | `20–45+ fps` on RTX GPUs | External (`Edge-TTS` / `GPT-SoVITS` / `CosyVoice`) | Basic / manual | Minimal (prompt + basic LLM pipe) | Apache-2.0 |
| **MuseTalk / SadTalker** | Batch / CUDA workstation | Local (often non-interactive) | Batch / near-RT depending on GPU | External | Not built in | None | MIT / Apache-2.0 |
| **HeyGen Interactive / Tavus / Simli** | Cloud SaaS GPUs | **Cloud** (sends audio/video/prompts off-box) | `24–30 fps` streamed | Cloud SaaS round-trip | Managed SaaS | SaaS webhooks only | Proprietary SaaS (per-minute pricing) |

---

## Quick Start (Summary)

Full step-by-step instructions (system deps, weights download, LLM setup, persona layout, USB webcam setup): **[docs/STRIX_HALO_SETUP.md](docs/STRIX_HALO_SETUP.md)**

```bash
# 1. Create ROCm venv on AMD Strix Halo (gfx1151, ROCm 10.2)
PYTHON=python3.12 HALOLIVE_INSTALL_ROCM_TORCH=1 bash bin/install-strix.sh
.venv/bin/pytest -v

# 2. Launch single-box Engine (:8791) + StrixLive Gateway (:8790)
MIND_URL=http://127.0.0.1:18102/v1 \
MIND_MODEL=halogen-qwen4-35b-a3b \
HALOLIVE_AVATAR_IMAGE=/path/to/portrait.png \
bash bin/run-strix.sh

# 3. Access from your laptop over SSH or mobile via Tailscale HTTPS (needed for WebRTC mic/camera)
ssh -N -L 8795:127.0.0.1:8790 -L 8791:127.0.0.1:8791 strix1   # -> http://localhost:8795
bash bin/enable-tailscale-https.sh                            # -> mobile WebRTC mic/camera
```

CPU-only smoke test on any machine (synthetic audio + solid-color frames):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" && pytest
python -m halolive.engine.server --backend mock --host 127.0.0.1 --port 8791
```

---

## Repository Layout

| Path | Purpose |
|---|---|
| [`halolive/engine/`](halolive/engine/) | ROCm/CPU/mock backends (`backends.py`), HTTP server (`server.py`), Kokoro/Chatterbox/Qwen3 TTS routing & acoustic pause splicing (`tts.py`), Parakeet ASR (`hip_nemo.py`), entity personas (`entities.py`). |
| [`halolive/video/`](halolive/video/) | `AvatarForcing` streaming ROCm worker (`avatarforcing_worker.py`, `avatarforcing.py`), DIS optical-flow transitions (`clip_joins.py`), **Motion Forge v2** `LivePortrait` human/animal renderer (`liveportrait_forge.py`, `_liveportrait_worker.py`), pose matching (`pose_match.py`), isolated `ZImagePipeline`/`FluxPipeline` portrait synthesis (`portrait_gen.py`, `_portrait_gen_worker.py`), and `LTX-Video` forge (`motion_forge.py`). |
| [`halolive/mind/`](halolive/mind/) | OpenAI tool loop (`agent.py`), 10-module tool hub (`tools/`), **21 Connectors & BYOK** (`connectors.py`), **Notion & Obsidian KB** (`knowledge.py`), Outlook Graph (`outlook.py`), MCP Bridge (`mcp.py`), Capabilities (`capabilities.py`), Tutor (`tutor.py`), Worktree Dispatcher (`agent_dispatcher.py`), Memory v2 (`memory.py`), `embeddings.py`, `projects_index.py`. |
| [`halolive/gateway_launcher.py`](halolive/gateway_launcher.py) & [`halolive/ui/`](halolive/ui/) | Modular middleware over SparkLive: desktop + touch mobile UI (`studio_overlay.css`, `studio_overlay.js`), Settings modal (Permissions, Zoom A/V Lab, Connectors), PiP controls, smart vision (`gateway_vision.py`), MJPEG passthrough, and latency telemetry. |
| [`HANDOFF.md`](HANDOFF.md) | Complete engineering resume & operations guide for continuing development from any harness. |
| [`halolive/local_av.py`](halolive/local_av.py) | Always-on V4L2 MJPEG camera passthrough (`30 fps` / zero-reencode), 17 hardware V4L2 image/lighting/lens controls, ALSA mic discovery, and runtime `LocalAVManager`. |
| [`halolive/vad.py`](halolive/vad.py) | Silero VAD ONNX wrapper with speaking echo-guard and `IncompleteTurnMerger`. |
| [`halolive/eval/`](halolive/eval/) | Reproducible benchmark harnesses (`benchmark_50*.py`, `benchmark_62_v5.py`, `benchmark_video_shootout.py`, `benchmark_cua_models.py`). |
| [`third_party/sparklive/`](third_party/sparklive/) | Unmodified vendored SparkLive v0.4.1 Python/WebRTC gateway and web client (see [`VENDOR.md`](third_party/sparklive/VENDOR.md)). |
| [`bin/`](bin/) & [`deploy/`](deploy/) | Installers/launchers (`install-strix.sh`, `run-strix.sh`), `enable-tailscale-https.sh` mobile HTTPS setup, `strixlive-companion.py` macOS helper bridge, and Docker/Podman profiles (`docker-compose.yml`). |

---

## License & Acknowledgments

- **License:** Apache-2.0 (`LICENSE`).
- **Upstream Attribution:** Built over unmodified **SparkLive v0.4.1** (Copyright 2026 Enntity Labs, Apache-2.0) in [`third_party/sparklive/`](third_party/sparklive/) — see [`NOTICE`](NOTICE).
- **Open Weights & Architecture Notes:** See [`RESEARCH.md`](RESEARCH.md), [`PORT_PLAN.md`](PORT_PLAN.md), [`STRIX_TEST.md`](STRIX_TEST.md), and [`docs/STRIX_HALO_SETUP.md`](docs/STRIX_HALO_SETUP.md) for upstream model licenses (`Kokoro-82M` Apache-2.0, `Parakeet-TDT-0.6B-v3` CC-BY-4.0, `Chatterbox Turbo` MIT, `Qwen3-TTS` Apache-2.0, `LTX-Video` Community License).
