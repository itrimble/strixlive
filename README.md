# StrixLive — Local Real-Time AI Talking Avatar for AMD Strix Halo

Native single-box ROCm engine, WebRTC/WebSocket gateway, streaming voice/VAD cascade, tool-calling local LLM bridge, and forward-only gesture pipeline for **AMD Strix Halo** (`Ryzen AI Max+ 395 · Radeon 8060S · gfx1151`), built over the vendored Apache-2.0 [`SparkLive`](third_party/sparklive/) frontend and gateway.

<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="StrixLive hero banner showing AMD Strix Halo specs, ~51 FPS face rendering, 132-246 ms Kokoro TTS, 102-136 tok/s 35B MoE LLM, 0.4-5 ms SQLite FTS5, and 21 W idle power" width="100%">
  <br>
  <sub><em>Single-machine execution on <strong>Bosgame M5 Strix1</strong> (AMD Ryzen AI Max+ 395 · Radeon 8060S <code>gfx1151</code> · ROCm 10.2.0 · 116.4 GiB unified GTT). Running a 35B MoE LLM + AvatarForcing + Kokoro + Parakeet + LTX-Video concurrently uses <code>31.3 GiB</code> total, leaving <code>~85.1 GiB</code> free.</em></sub>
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
        <img src="docs/assets/ui/ui-access-settings.png" alt="StrixLive Codex-style Access and Capabilities modal" width="100%">
      </a>
      <br>
      <strong>Access &amp; Capabilities Control Center</strong>
      <br>
      <sub>Granular toggles for Shared Folders RAG, Multi-Engine Web Search, Cua Driver MCP, Tutor Mode, Worktree Coding Agents, and approval gates.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="docs/assets/ui/ui-tutor-stage.png">
        <img src="docs/assets/ui/ui-tutor-stage.png" alt="StrixLive Split-Stage Tutor lesson slide card alongside avatar" width="100%">
      </a>
      <br>
      <strong>Tutor Slides &amp; Plain-English Split Stage</strong>
      <br>
      <sub>Subject decks, quizzes, git diffs, and error breakdowns displayed on stage while narrated aloud cleanly.</sub>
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
        <li><strong>~51 FPS Face Synthesis &amp; Tuned Lip Sync:</strong> <code>AvatarForcing</code> (<code>NFE=12</code>, <code>HALOLIVE_AF_A_CFG=3.5</code>, <code>HALOLIVE_AF_SHARPEN=0.12</code>) renders 512×512@25 fps 10-frame chunks in <code>~195–207 ms</code> (<code>48.4–51.4 FPS</code>, ~2× real time) with active-speech <code>wav2vec2</code> normalization, pink-noise speech tail padding, <code>+50%</code> mouth-cavity dynamic range vs. <code>cfg=2.0</code>, pause-gated RoPE reanchoring, and DIS optical-flow transitions (<code>inset_joins</code>, <code>inset_entry_join</code>, <code>flow_bridge</code>) cutting abrupt &gt;20 px jumps from <code>52</code> to <code>0</code> in offline audits.</li>
        <li><strong>Motion Forge v2 (LivePortrait + LTX-Video + On-Demand Portrait Gen):</strong> Generates pose-matched, identity-locked gestures (<code>wink</code>, <code>nod</code>, <code>head-shake</code>, <code>smile</code>, <code>laugh</code>) via isolated <code>LivePortrait ROCm fp16</code> or <code>ltxv-2b-0.9.8-distilled</code> with side-by-side <strong>Compare / Use take</strong> controls, DIS optical-flow <code>inset_joins</code>, plus isolated subprocess portrait synthesis (<code>ZImagePipeline</code> / <code>FluxPipeline</code>) via <code>/v1/images/generations</code>.</li>
        <li><strong>Pluggable TTS, Sub-5ms Normalizer &amp; Voice Ref Capture:</strong> Ships <strong>Kokoro-82M</strong> default (<code>98–246 ms</code>), per-persona <code>tts.txt</code> routing to <strong>Chatterbox Turbo 350M</strong> (<code>0.46–0.52× RTF</code>) or <strong>Qwen3-TTS-12Hz-{0.6B,1.7B}-Base</strong>, sub-millisecond A7–A18 <code>speech_norm.py</code> (<code>0.16 ms</code> median, zero raw <code>$ / ^ ~ ° √</code> leaks), live <code>/v1/live/voice_ref</code> <code>.wav</code> upload + auto-ASR, <code>[pause Ns]</code> silence splicing, and speaker-synced captions.</li>
        <li><strong>Echo-Guarded VAD, Barge-In &amp; VBD Voice Bridge:</strong> CPU <strong>Silero VAD ONNX</strong> + <code>Parakeet-TDT-0.6B-v3</code> stops playback in <strong>0.8–3.1 ms</strong> while rejecting bleed, pairs with <code>IncompleteTurnMerger</code>, and exposes <code>/v1/vbd/dictate</code> for Handy / <code>~/.voice-stack</code> dictation.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <h3>56-Tool Hub, CUA, Tutor &amp; Worktree Agents</h3>
      <ul>
        <li><strong>35B MoE Mind, Multi-Search &amp; 4-Server MCP Hub:</strong> Streams <code>halogen-qwen4-35b-a3b</code> (<strong><code>102–136 tok/s</code></strong>, <strong><code>12/14</code></strong> CUA score vs <code>Muse-Glimmer-30B</code> <code>7/14</code>) across <strong>32 built-in + 24 MCP tools</strong>: Brave Search MCP, Exa.ai, Tavily, Serper, <code>Cua Driver</code> (12 tools w/ <em>Approve Once / Deny</em> UI), GitHub, Hugging Face, <code>shared-brain</code> (6), and <code>fleet-machines</code> (4).</li>
        <li><strong>Tutor Mode, Worktree Dispatcher &amp; Shared Folders RAG:</strong> Any-subject <strong>Tutor Mode</strong> (<code>tutor.sqlite</code> decks, speaker notes, quizzes) + docked <strong>Plain-English Split Stage</strong>, approval-gated isolated <code>git worktree</code> coding-agent dispatcher (Claude Code / Codex), user-shared FTS5 RAG folders, per-project resume tracking, and <strong>Memory v2</strong> (<code>EmbeddingGemma-2 768d</code> CPU at <code>87.0 ms</code>).</li>
        <li><strong>Always-On 20–30 FPS USB Webcam + Switcher:</strong> Direct hardware MJPEG passthrough (<code>/v1/local/camera.mjpg</code>) at <code>3.5%</code> CPU, runtime host/browser camera &amp; mic switcher, draggable/resizable PiP box, and <strong>⇄ mirror toggle</strong>.</li>
        <li><strong>Live Hostname, Latency &amp; Dynamic Stack UI:</strong> Top-bar telemetry pill (<code>strix1 · 195 ms chunk</code>) and Engine drawer <strong>Stack</strong> readout synced live with <code>/health</code> (active tool count + connected MCP servers) and persona switches.</li>
      </ul>
    </td>
  </tr>
</table>

---

## Performance Gains & Benchmarks on `strix1`

<p align="center">
  <img src="docs/assets/avatar-benchmark-card.png" alt="StrixLive Avatar Benchmark card measured on 1x AMD Strix Halo showing Studio Speech (51 FPS, 195 ms, 84/88), Long-Form Recital (51 FPS, 132 ms, 82/88), Motion + DIS Flow (25 FPS, 131 ms DIS join, 0 Jumps), and Stylized Animal (25 FPS, 246 ms, 136/136 pytest)" width="100%">
  <br>
  <sub><strong>StrixLive Avatar Benchmark Summary</strong> — Visual pipeline scorecard rendered directly from measured <code>strix1</code> performance and evaluation runs (<a href="https://strixlive.remnantsecurity.com/">interactive version on the live site</a>).</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/benchmark-latency.svg" alt="Measured StrixLive component gains: AvatarForcing ~51 FPS vs FlashHead Pro 2.26 FPS, Kokoro 132-246 ms vs Chatterbox 2149 ms, FTS5 0.4-5 ms vs SMB 8528 ms, 21 W idle vs 51 W spin-wait" width="100%">
      <br>
      <sub><strong>Measured Component Gains (Before vs. After)</strong> — Replacing 3D diffusion + spin-wait polling + SMB recursive crawls with AvatarForcing + Kokoro + FTS5 + interrupt-driven ROCm execution.</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="docs/assets/benchmark-suites.svg" alt="StrixLive evaluation scores across bench50_v2 (81-83/88), bench50_v3 (66/88 auto, 2/6 live), and bench50_v4 (72/88 auto, 2/6 live)" width="100%">
      <br>
      <sub><strong>End-to-End 50-Prompt Evaluation Suites</strong> — Reproducible regression tracking across reasoning constraints, tool/SSRF/secret boundaries, ASR roundtrips, persona switching, and live barge-in.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/benchmark-cua-models.svg" alt="Head-to-head CUA benchmark on strix1: halogen-qwen4-35b-a3b (12/14, 432ms TTFT, 67.8 tok/s) vs Muse-Glimmer-30B-UD-Q4_K_XL (7/14, 10.3-18.7s)" width="100%">
  <br>
  <sub><strong>CUA Model Head-to-Head on <code>strix1</code></strong> — Evaluating Cua Driver MCP accuracy and turn speed between resident <code>halogen-qwen4-35b-a3b</code> (MoE) and <code>unsloth/Muse-Glimmer-30B-GGUF:UD-Q4_K_XL</code> (dense 30B GGUF).</sub>
</p>

### Measured Benchmarks on `strix1`

All figures below were measured directly on **Bosgame M5 (`strix1`)** running `halogen-qwen4-35b-a3b` + `StrixLive` (`entity=amanda`, `tts=kokoro`, `HALOLIVE_AF_NFE=12`):

| Subsystem | Model / Path | Measured Performance on `strix1` | Unified Memory Footprint |
|---|---|---|---|
| **Face Engine** | `AvatarForcing` (`NFE=12, cfg=3.5, sharpen=0.12, closure_boost=0.65`, 25 fps) | **`195.9 ms`** / 10f chunk (**`51.04 FPS`**, range `48.4–51.4`) | `~6.4–6.7 GiB` · pink-noise tail &amp; active norm |
| **Voice TTS (Default)** | `Kokoro-82M` (`0.9.4`, blended voice) | **`132.1–246.4 ms`** short utterances (`0.03–0.04× RTF`) | Inside engine proc |
| **Voice TTS (Cloning)** | `Chatterbox Turbo 350M` / `Qwen3-TTS-12Hz-{0.6B,1.7B}-Base` | Chatterbox **`1.46–2.15 s` (`0.46–0.52× RTF`)** · Qwen3-1.7B ICL `5.69–7.79 s (1.46–1.81×)` | `/v1/live/voice_ref` upload · `trim_speech_silence` |
| **Ears (ASR + VAD)** | `Parakeet-TDT-0.6B-v3` + `Silero ONNX` | **`78.9–162.9 ms`** ASR · `0.055 ms/frame` VAD | Inside engine proc |
| **Local LLM Mind** | `halogen-qwen4-35b-a3b` (256K ctx) | **`102–136 tok/s`** · **`~58–95 ms`** direct warm TTFT | `24.8 GiB` (separate container) |
| **Projects Search** | SQLite FTS5 (`5,453` docs, `325` repos) | **`0.4–5.0 ms`** (vs. `8,528 ms` SMB tree walk) | `85 MB` disk cache |
| **Memory Embeddings** | `EmbeddingGemma-2` (CPU `bfloat16`, `768d`) + `SQLite FTS5` | **`35.2 ms`** encode · **`87.0 ms`** warm paraphrase recall (`0%` GPU) | CPU RAM only |
| **Transition Continuity** | DIS Optical Flow (`inset_joins`, `inset_entry_join`, `flow_bridge`) | **`131 ms`** median CPU join · **`0`** &gt;20 px jumps offline | Inside engine proc · RoPE reanchor |
| **Test Suite** | `pytest` unit, contract, tool, memory &amp; motion audits (`strix1`) | **`158 / 158` passing** (`0` failures, `0` skipped, `rc=0`) | CI / local verification |
| **Motion Forge v2** | `LivePortrait` (`ROCm fp16`) + `LTX-Video-0.9.8-distilled` | **`12.3–22.5 s`** offline per 10–110f clip (0% live GPU playback) | Isolated `.venv-liveportrait` |
| **Portrait Gen (Studio)** | `ZImagePipeline` (`z-image-turbo`) / `FluxPipeline` subprocess (`/v1/images/generations`) | **`74.3 s`** (`768×768`, 8 steps) | **`0 GB` VRAM retained** after exit |
| **USB Camera Preview** | Logitech C922 `/dev/video0` MJPEG stream | **`20.3 fps`** live stream (`3.5%` gateway CPU) | Zero-copy passthrough |
| **Idle Chip Draw** | `HSA_ENABLE_INTERRUPT=1` + 0%-GPU idle cache | **`21 W`** whole-chip (`49–53°C` GPU edge, **`85.1 GiB` free**) | `31.3 GiB` total / `116.4 GiB` |

### 50-Prompt Evaluation Suites (`v2` · `v3` · `v4`)

We track three progressive 50-question harnesses under [`halolive/eval/`](halolive/eval/) on the live running server:

| Suite | Focus | Automated Score (`#1–#44`) | Key Live & Telemetry Highlights |
|---|---|---|---|
| [`benchmark_50.py`](halolive/eval/benchmark_50.py) (`bench50_v2`) | Baseline accuracy, Parakeet ASR, Kokoro RTF, barge-in, session recall | **`82 / 88`** *(latest `39×2, 4×1, 1×0`; peak `83/88`)* | Barge-in stop **`1.0–2.0 ms`**; Parakeet 5/5 technical names (`SwiftUI`, `SpriteKit`, `WebRTC`, `DGX Spark`, `Glitter`) & Spanish switch pass. |
| [`benchmark_50_v3.py`](halolive/eval/benchmark_50_v3.py) (`bench50_v3`) | Strict component isolation, formatting, multi-step state swaps, forbidden-tool enforcement (`= 0`) | **`78 / 88`** auto (`39×2, 0×1, 5×0`) · **`5 / 6`** live *(up from `66/88`, `2/6`)* | `#16`–`#23`, `#25`–`#44` score `2/2` (`#36` diagnostics, `#37` 0-call names, `#40` client stall contrast); live `#45`, `#47` (`2.46s`), `#48`, `#49` (`2.1ms` stop), `#50` pass. |
| [`benchmark_50_v4.py`](halolive/eval/benchmark_50_v4.py) (`bench50_v4`) | Full StrixLive stack: Live Weather (`LA` vs `TX`), YouTube/Web readers, `Golfprompt` FTS5, SSRF/secret blocks, personas, memory | **`84 / 88`** auto (`41×2, 2×1, 1×0`) · **`4 / 6`** live *(peak live `6/6`; progressed `72 → 81 → 84 / 88`)* | `_StreamProseCleaner` strips markdown bullets/headings cleanly (`#2` `2/2`), `#3` silent negative constraints `2/2`, quoted injection `#27` `2/2`, `#44` latency history `2/2`. |
| [`benchmark_62_v5.py`](halolive/eval/benchmark_62_v5.py) (`bench62_v5`) | Strict v5 reasoning (`#7` `5:20 PM`), `0x7f000001` hex SSRF, GitHub/HF/worktree intent, + **A7–A18 TTS Pronunciation** | **`102 / 112`** auto (`81/88` core + `21/24` TTS `A7–A18`) · `0` forbidden calls | `speech_norm.py` **`0.16 ms`** median (`<=30 ms` budget), `0` raw symbol leaks; live barge-in **`3.1 ms`**, Kokoro turn **`98.2 ms`**, video **`198.5 ms`** chunk. |
| [`benchmark_cua_models.py`](halolive/eval/benchmark_cua_models.py) (`CUA Head-to-Head`) | Structured `cua-driver` MCP tool selection (`list_windows`, bounded `get_window_state`, browser DOM vs click, `element_token`, diff card, restraint) | **`12 / 14`** (`halogen-qwen4-35b-a3b`) vs **`7 / 14`** (`Muse-Glimmer-30B-UD-Q4_K_XL`) | `halogen` runs at **`432.2 ms`** TTFT / **`67.8 tok/s`** (`0 GiB` extra RAM) vs `Muse-Glimmer-30B` **`10.3–18.7 s`** per turn (`~18.6 GiB`). |

---

## Comparable Software Comparison

How **StrixLive** compares against alternative local and cloud talking-avatar stacks:

| System | Target Hardware | Privacy / Local | Real-Time Face FPS | Typical Voice TTS Latency | Barge-In / VAD | Built-In Agent Tools & Local Search | License |
|---|---|---|---|---|---|---|---|
| **StrixLive (This Repo)** | **1× AMD Strix Halo** (128 GB unified, ROCm 10.2) | **100% local** (no cloud GPU) | **~51 FPS gen → 25 fps stream** (`AvatarForcing` NFE=12) | **`98–246 ms`** (Kokoro + `0.16 ms` Norm; Chatterbox/Qwen3 optional) | Silero ONNX + echo-guard + **`<3.1 ms`** flush + VBD bridge | Yes — **56 tools** (32 built-in + 24 MCP: Brave, Cua Driver, Shared-Brain, Fleet), Tutor, Worktrees, Z-Image-Turbo | Apache-2.0 *(weights separate)* |
| **SparkLive / Glitter** *(upstream)* | NVIDIA DGX Spark / CUDA TensorRT | Local on NVIDIA GPU | `25 fps` target (`Glitter` TensorRT) | Local NVIDIA TRT stack | `EnergyVAD` + WebRTC AEC | Base HTTP/LLM bridge (no FTS5 / USB MJPEG switcher) | Apache-2.0 |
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

# 3. Access from your laptop over SSH (localhost enables browser WebRTC mic)
ssh -N -L 8795:127.0.0.1:8790 -L 8791:127.0.0.1:8791 strix1
# Open http://localhost:8795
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
| [`halolive/mind/`](halolive/mind/) | OpenAI tool loop (`agent.py`), stdio/HTTP **MCP Bridge** (`mcp.py`), **Access & Approval Queue** (`capabilities.py`), **Tutor Mode** (`tutor.py`), **Plain-English Stage Cards** (`narration.py`), **Worktree Coding Dispatcher** (`agent_dispatcher.py`), **VBD Voice Bridge** (`vbd_bridge.py`), **Memory v2** (`memory.py`), **EmbeddingGemma-2** (`embeddings.py`), **SQLite FTS5** (`projects_index.py`), and 32 tools (`tools.py`). |
| [`halolive/gateway_launcher.py`](halolive/gateway_launcher.py) | Middleware wrapper around SparkLive: UI branding, draggable/resizable/mirrored PiP, **Memory** & **Motion Forge v2** UI tabs, Engine Stack & AV Sources controls, MJPEG passthrough, incomplete-clause merge hook, and real-time latency telemetry. |
| [`HANDOFF.md`](HANDOFF.md) | Complete engineering resume & operations guide for continuing development from any harness. |
| [`halolive/local_av.py`](halolive/local_av.py) | Always-on V4L2 MJPEG camera passthrough (`30 fps` / zero-reencode), ALSA mic discovery, and runtime `LocalAVManager`. |
| [`halolive/vad.py`](halolive/vad.py) | Silero VAD ONNX wrapper with speaking echo-guard and `IncompleteTurnMerger`. |
| [`halolive/eval/`](halolive/eval/) | Reproducible 50-prompt benchmark harnesses (`benchmark_50.py`, `benchmark_50_v3.py`, `benchmark_50_v4.py`). |
| [`third_party/sparklive/`](third_party/sparklive/) | Unmodified vendored SparkLive v0.4.1 Python/WebRTC gateway and web client (see [`VENDOR.md`](third_party/sparklive/VENDOR.md)). |
| [`bin/`](bin/) & [`deploy/`](deploy/) | One-command installers/launchers (`install-strix.sh`, `run-strix.sh`) and Docker/Podman profiles (`docker-compose.yml`). |

---

## License & Acknowledgments

- **License:** Apache-2.0 (`LICENSE`).
- **Upstream Attribution:** Built over unmodified **SparkLive v0.4.1** (Copyright 2026 Enntity Labs, Apache-2.0) in [`third_party/sparklive/`](third_party/sparklive/) — see [`NOTICE`](NOTICE).
- **Open Weights & Architecture Notes:** See [`RESEARCH.md`](RESEARCH.md), [`PORT_PLAN.md`](PORT_PLAN.md), [`STRIX_TEST.md`](STRIX_TEST.md), and [`docs/STRIX_HALO_SETUP.md`](docs/STRIX_HALO_SETUP.md) for upstream model licenses (`Kokoro-82M` Apache-2.0, `Parakeet-TDT-0.6B-v3` CC-BY-4.0, `Chatterbox Turbo` MIT, `Qwen3-TTS` Apache-2.0, `LTX-Video` Community License).
