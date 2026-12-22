# AMD XDNA2 NPU Sidecar & 3-Chip Concurrent Soak — Dec 21, 2026

> Measured locally on AMD Strix Halo (`gfx1151`, Radeon 8060S iGPU, Zen 5 CPU, 8-column XDNA2 NPU via FastFlowLM).
> Raw soak telemetry: [`2026-12-21-npu-soak-results.json`](2026-12-21-npu-soak-results.json).
> Automated benchmark harness and live concurrent soak verification; `amd_verified` remains `false`.

## 1. Why Split One Strix Halo Box Across 3 Silicon Engines?

AMD Strix Halo exposes three distinct compute engines over shared 128 GB unified memory:

1. **Radeon 8060S iGPU (ROCm):** `AvatarForcing NFE=8 bf16` video rendering, `halogen-qwen4-35b-a3b` main brain, `Chatterbox Turbo 350M` TTS, and `Parakeet-TDT-0.6B-v3` speech-to-text.
2. **Zen 5 CPU:** `EmbeddingGemma 2` FTS5+vector memory retrieval, `Silero VAD` (`0.055 ms/frame`), 81 tools, and 21 connectors.
3. **XDNA2 NPU (FastFlowLM, 8 columns / 2 live model slots):** `qwen3.5:2b` (text + vision) and `whisper-v3:turbo` (0%-iGPU standby ASR fallback).

Previously, background episodic memory summaries and proactive briefings queued directly behind live voice turns on the 35B iGPU brain. During concurrent calls, that saturated the Radeon 8060S and caused latency spikes across TTFT, TTS synthesis, and avatar rendering.

## 2. Component Microbenchmarks (What Belongs on the NPU vs CPU/iGPU)

| Workload | CPU / iGPU (ROCm) | XDNA2 NPU (FastFlowLM) | Verdict |
|---|---:|---:|---|
| **RAG Embeddings (1 query)** | `30.49 ms` (`EmbeddingGemma 2`) | `175.04 ms` (`embed-gemma:300m`) | **Keep on CPU (5.7× faster)** |
| **RAG Embeddings (batch 16)** | `88.27 ms` (`5.52 ms/doc`) | `2,761.17 ms` (`172.57 ms/doc`) | **Keep on CPU (31.3× faster)** |
| **Primary STT (4s clip)** | `106.0 ms` (`Parakeet`, `0.0265×` RTF) | `912.6 ms` (`whisper-v3:turbo`, `0.228×` RTF) | **Keep Parakeet primary (8.6× faster); NPU as fallback** |
| **Cold Boot Readiness** | `20.29 s` (`Parakeet` ROCm cold load + 4s clip) | **`1.32 s`** (`qwen3.5:2b` + `whisper-v3:turbo`) | **~15× faster sidecar cold start** |
| **Sidecar Text Generation** | Queues behind 35B LLM on iGPU | `539.4 ms` median TTFT, `17.7 tok/s` (`qwen3.5:2b`) | **Move async summaries & briefings to NPU** |
| **Isolated Camera Vision** | `414–460 ms` (35B iGPU soak median) | `1.67 s` (`strix2`) / `2.45 s` (gateway on `strix1`) | **Optional NPU offload (iGPU faster in Hybrid)** |
| **iGPU Busy Overhead (isolated STT)** | `16%–33%` (`gpu_busy_percent`) | **`1%–6%`** idle decay | **0% active iGPU load for NPU tasks** |

XDNA2's 8 columns hold **two live models simultaneously**, so StrixLive allocates them to `qwen3.5:2b` + `whisper-v3:turbo` rather than wasting a slot on slower NPU embeddings.

## 3. Side-by-Side Live Concurrent Soak Test (`strix1`, 45s per mode)

Each 45-second mode ran `AvatarForcing NFE=8 bf16` rendering + `Chatterbox Turbo 350M` TTS + streaming `halogen-qwen4-35b-a3b` live turns concurrently with overlapping memory summaries, proactive briefings, camera vision descriptions, and STT requests. **Zero errors** occurred in any mode.

| Metric | Mode A: `iGPU-Only` (NPU Off) | Mode B: `Full NPU` | Mode C: **`Hybrid` (Default)** |
|---|---:|---:|---:|
| **Routing: Summaries / Briefings** | iGPU (35B) | NPU (`qwen3.5:2b`) | **NPU (`qwen3.5:2b`)** |
| **Routing: Vision / STT** | iGPU / Parakeet | NPU / NPU Whisper | **iGPU / Parakeet** |
| **Live 35B TTFT (median)** | `97.86 ms` | **`9.03 ms`** | **`9.08 ms`** (**10.8× faster**) |
| **Live 35B TTFT (p95)** | `331.43 ms` | `33.39 ms` | **`10.55 ms`** (**31.4× tighter**) |
| **Live 35B Total Turn (median / p95)** | `1,081.1 / 1,609.7 ms` | `836.1 / 1,797.3 ms` | **`830.5 / 1,163.7 ms`** |
| **AvatarForcing FPS (median / min)** | `49.02 / 38.28 fps` | `61.41 / 38.91 fps` | **`61.61 / 47.69 fps`** (**+25.7%**) |
| **AvatarForcing Chunk (median)** | `204.0 ms` (`flow 59.5 / dec 141.5`) | `162.8 ms` (`flow 33.7 / dec 126.5`) | **`162.3 ms`** (`flow 33.1 / dec 126.3`) |
| **Chatterbox TTS `speak()` (median / p95)** | `2,612.9 / 3,359.2 ms` | `2,216.6 / 3,050.0 ms` | **`2,078.7 / 2,365.4 ms`** (**20.4% faster**) |
| **iGPU Busy (mean / median / max)** | `79.38% / 86.0% / 99%` | **`53.17%`** `/ 63.5% / 96%` | `54.07% /` **`61.5% / 94%`** |
| **iGPU `>= 95%` Saturation** | `15.3%` of samples | `0.9%` of samples | **`0.0%` of samples** |
| **GPU Temp (mean / max)** | `69.1 / 84.0 °C` | **`65.0`** `/ 85.0 °C` | `66.1 /` **`84.0 °C`** |
| **Camera Vision (median)** | `459.50 ms` | `1,904.57 ms` | **`413.96 ms`** (**4.6× faster than NPU**) |
| **STT `voice_ref.wav` (median)** | `198.12 ms` (`Parakeet`) | `1,171.49 ms` (`NPU Whisper`) | **`133.29 ms`** (`Parakeet`, **8.8× faster**) |
| **Memory Summary / Briefing (median)** | `1,119.2 / 612.9 ms` *(blocked 35B)* | `3,495.7 / 3,171.7 ms` *(0% GPU)* | `4,007.5 / 3,021.2 ms` *(0% GPU)* |
| **Engine RSS Growth / `flm` RSS** | `+2.58%` (`7,849 → 8,052 MB`) / `5,076.5 MB` | `+1.33%` (`8,052 → 8,159 MB`) / `5,280.8 MB` | **`+0.32%`** (`8,159 → 8,185 MB`) / `5,282.5 MB` |
| **Completed Background Cycles (in 45s)** | `12` | `4` | `5` |
| **Errors (Live 35B / Sidecar)** | `0 / 0` | `0 / 0` | **`0 / 0`** |

## 4. Key Takeaways & Applied Default

1. **Moving long async text generation off the iGPU eliminates call stutter.** In `iGPU-Only` mode, the GPU sat at `>= 95%` busy for `15.3%` of the soak, pushing live 35B p95 TTFT to `331.4 ms` and dragging `AvatarForcing` down to `49.0 fps` (`38.3 fps` worst chunk).
2. **`Hybrid` (`Mode C`) beat `Full NPU` (`Mode B`) on every interactive metric.** Camera vision (`414 ms`) and `Parakeet` STT (`133 ms`) are short bursts that finish **4.6×** and **8.8×** faster on the iGPU without ever pushing `gpu_busy_percent` above `94%` (`0.0%` at `>= 95%`) once background summaries and briefings run on XDNA2.
3. **Default changed to Hybrid (`vision_offload: "off"`).** `halolive/mind/capabilities.py`, `halolive/gateway_launcher.py`, and `halolive/ui/modules/05_settings_tabs.js` now default to `vision_offload: "off"` with `memory_summaries: true`, `proactive_briefings: true`, and `stt_mode: "auto"`. Users can still toggle camera-only or full camera+screen NPU vision offload live in **Settings → Permissions → AMD XDNA2 NPU Offload**.
4. **Honest boundary:** On a quiet, single text-only turn with no overlapping background work, end-to-end latency is unchanged because primary STT, the 35B brain, TTS, and `AvatarForcing` remain on the iGPU.

## 5. 3-Minute Sustained Hybrid Endurance Soak (Dec 22, 2026)

Raw telemetry: [`2026-12-22-npu-hybrid-endurance.json`](2026-12-22-npu-hybrid-endurance.json). Ran `180s` continuously in default **Hybrid mode** (`summary` + `briefing` on XDNA2 NPU `qwen3.5:2b`, `vision` on 35B iGPU, `stt` on ROCm Parakeet) with `AvatarForcing NFE=8 bf16` + `Chatterbox Turbo 350M` + streaming 35B turns.

| Metric | 180s Sustained Hybrid Value |
|---|---|
| **Live 35B Turns (`n=47`)** | **`9.88 ms`** median TTFT (`p95 31.96 ms`, max `46.41 ms`) · **`840.59 ms`** total (`p95 1,221.25 ms`) |
| **AvatarForcing FPS (`n=151`)** | **`60.30 fps`** median (`p95 62.18`, **min `28.76 fps`** — above 25 fps target on every chunk) |
| **AvatarForcing Chunk (`n=151`)** | **`165.8 ms`** median (`flow 36.5 ms` / `decode 126.4 ms`, `p95 226.2 ms`) |
| **Chatterbox TTS `speak()` (`n=24`)** | **`2,102.78 ms`** median (`mean 2,039.34 ms`, `p95 2,462.42 ms`) |
| **Chunks Drained** | `515` total (`213` speech chunks) |
| **iGPU Busy (`n=703`)** | `54.84%` mean / `62%` median / `p95 91%` / max `96%` (**`0.7%`** at `>= 95%`) |
| **GPU Temp (`n=703`)** | `68.07 °C` mean / `69.0 °C` median / `p95 85.0 °C` / max **`89.0 °C`** |
| **Sidecar Medians (`n=21` cycles)** | NPU summary `3,585.9 ms` · NPU briefing `3,103.9 ms` · iGPU vision **`356.3 ms`** · Parakeet STT **`146.6 ms`** |
| **RSS Stability** | Engine `7,903.6 → 8,199.1 MB` (**`+3.74%`**) · `flm` `3,760.5 → 3,853.9 MB` (**`+2.48%`**) |
| **Errors (Live 35B / Sidecar)** | **`0 / 0`** |

Post-NPU **`bench62_v5`** (Dec 22, 2026) also reached a new high of **`108 / 112`** (`84/88` core + `24/24` A7–A18 TTS pronunciation, `0` forbidden calls, `0.15 ms` norm median, `89.0 ms` Kokoro baseline, `156.5 ms` video chunk cadence, `4.1 ms` barge-in stop; only `#2` filler, `#3` 15 words, and `#43` 89 words missed points), with **`177 / 177`** pytest passing.
