---
project: strixlive
title: "Splitting StrixLive Across AMD Strix Halo's GPU, CPU, and NPU"
summary: "Moving slow background summaries onto AMD Strix Halo's neural processor cut first-word wait times by 10x, pushed video back past 60 frames a second, and hit a new 108 out of 112 speech test high."
format: longform
category: apps
tags:
  - strix-halo
  - local-ai
  - benchmarks
  - voice-audio
stats: 35B TTFT = 9.1 ms | Hybrid FPS = 61.6 | Endurance = 180s, 0 errs | bench62_v5 = 108 / 112
---

On a single desktop box, running a live talking avatar stops feeling snappy the moment background chores pile up. Earlier this week, StrixLive ran smoothly whenever I stayed quiet, yet asking it to summarize past conversations or draft a morning briefing while talking made the video dip and stretched replies out noticeably. Moving those slower background writing tasks onto the built-in neural processor inside AMD Strix Halo fixed the stall without slowing down live voice or camera turns, because the graphics chip stays focused on drawing the face and answering right away.

The catch surprised me. Putting everything on the neural processor actually made the assistant feel worse on short bursts like looking through the webcam or transcribing a sentence. Once I measured all three chips side by side under real concurrent load, a split hybrid setup beat both the graphics-only baseline and the full neural-processor mode on every metric a caller waits for.

![Four-panel benchmark card comparing iGPU-Only, Full NPU, and Hybrid concurrent soak modes across 35B TTFT, AvatarForcing FPS, Chatterbox TTS latency, and GPU saturation on AMD Strix Halo.](benchmark-npu-soak.png)

*Three-mode 45-second concurrent soak comparing iGPU-Only, Full NPU, and Hybrid routing on AMD Strix Halo, measured December 21 and 22, 2026.*

## What the live soak test actually showed

Following up on [getting StrixLive to 61 FPS and 81 tools](/strixlive/2026-12-19/), I stood up FastFlowLM (`flm serve qwen3.5:2b -a whisper-v3:turbo --pmode performance --port 13307`) on Strix Halo's 8-column XDNA2 NPU. Both models boot together in 1.32 seconds, which is roughly 15 times faster than cold-loading ROCm Parakeet (20.29 seconds). Then I ran a 45-second concurrent soak in three modes while `AvatarForcing` NFE=8 bf16 rendered Amanda, `Chatterbox Turbo 350M` generated speech, and `halogen-qwen4-35b-a3b` streamed live replies alongside overlapping memory summaries, proactive briefings, camera glances, and speech-to-text calls. Zero errors showed up in any mode.

| Metric | iGPU-Only (NPU Off) | Full NPU Offload | Hybrid (New Default) |
|---|---:|---:|---:|
| Live 35B TTFT (median / p95) | 97.9 / 331.4 ms | 9.0 / 33.4 ms | 9.1 / 10.6 ms |
| Live 35B Total Turn (median) | 1,081 ms | 836 ms | 830 ms |
| AvatarForcing FPS (median / min) | 49.0 / 38.3 fps | 61.4 / 38.9 fps | 61.6 / 47.7 fps |
| Chatterbox TTS `speak()` | 2,613 ms | 2,217 ms | 2,079 ms |
| Time at >=95% iGPU Busy | 15.3% (max 99%) | 0.9% (max 96%) | 0.0% (max 94%) |
| Camera Vision (median) | 460 ms | 1,905 ms | 414 ms |
| Speech-to-Text (median) | 198 ms | 1,171 ms | 133 ms |

In iGPU-Only mode, the Radeon 8060S spent 15.3% of the soak pegged at 95% utilization or higher. That contention pushed live 35B p95 time to first token out to 331.4 ms, dropped `AvatarForcing` down to 49.0 fps with a 38.3 fps low, and tacked over 530 ms onto Chatterbox voice synthesis. Offloading episodic summaries and briefings onto `qwen3.5:2b` on XDNA2 immediately pulled median TTFT down to 9.1 ms (10.8× faster) and collapsed p95 to 10.6 ms (31.4× tighter), while `AvatarForcing` climbed back to 61.6 fps median with a 47.7 fps floor.

## Why Hybrid beat going all-in on the NPU

The biggest practical lesson was learning what *not* to move. Because XDNA2's eight AIE2P columns hold two live model contexts at once, every slot counts. Microbenchmarking each job individually showed huge gaps on short, bursty workloads.

![Comparison chart showing short-burst workloads faster on CPU and iGPU (embeddings, Parakeet STT, camera vision) versus zero-GPU background sidecars on the XDNA2 NPU.](benchmark-npu-split.png)

*Component microbenchmarks and concurrent soak medians showing where Zen 5 CPU and Radeon 8060S beat XDNA2 NPU, captured December 22, 2026.*

- **Memory embeddings stay on Zen 5 CPU:** `EmbeddingGemma 2` encoded a single query in 30.5 ms versus 175.0 ms on NPU `embed-gemma:300m` (5.7× faster), and a batch of 16 documents finished in 88.3 ms versus 2,761 ms (31.3× faster).
- **Live speech recognition stays on ROCm Parakeet:** On an isolated 4-second clip, Parakeet finished in 106 ms versus 913 ms on NPU `whisper-v3:turbo` (8.6× faster). During the concurrent soak, Parakeet stayed at 133 ms median versus 1,171 ms for NPU Whisper (8.8× faster), keeping Whisper strictly as a 0%-iGPU standby fallback.
- **Fast camera glances stay on the 35B iGPU by default:** Once long background text generation left the GPU, the 35B model handled portrait vision in 414 ms during the soak versus 1,905 ms on NPU `qwen3.5:2b` (4.6× faster), without ever pushing GPU busy past 94%.

I flipped StrixLive's default `vision_offload` setting from `"camera"` to `"off"` in `halolive/mind/capabilities.py`, `halolive/gateway_launcher.py`, and the Settings panel so Hybrid runs out of the box. You can still toggle camera-only or camera-plus-screen NPU vision offload live inside Settings if you'd rather keep frames completely off the graphics chip.

![Architecture diagram mapping StrixLive across AMD Strix Halo's 128 GB unified memory: Radeon 8060S iGPU, Zen 5 CPU, and XDNA2 NPU with FastFlowLM live settings controls.](architecture-3chip.png)

*StrixLive 3-chip workload split across Radeon 8060S iGPU, Zen 5 CPU, and XDNA2 NPU with live Settings controls, updated December 22, 2026.*

## Three minutes of endurance, live telemetry, and a 108/112 bench high

Short 45-second runs catch obvious stalls, though they can hide slow memory leaks or creeping temperatures. I wired thread-safe call and latency counters (`npu_telemetry()`) plus live sysfs `gpu_busy_pct` reading into `halolive/engine/npu_sidecar.py` and the Engine Stack drawer, then ran a sustained 180-second Hybrid soak on `strix1` with 47 streaming 35B turns, 24 Chatterbox speech calls, 151 `AvatarForcing` chunks, and 21 overlapping sidecar cycles.

Nothing tripped. Median 35B TTFT stayed at 9.88 ms (p95 31.96 ms), `AvatarForcing` held 60.30 fps median with even the slowest single chunk at 28.76 fps (still above the 25 fps target), Chatterbox stayed at 2,103 ms median, and the GPU hit 95% busy in just 0.7% of 703 samples with an 89.0°C peak. Engine RSS drifted just +3.74% (`7,903.6 MB` to `8,199.1 MB`) and `flm` RSS moved +2.48% (`3,760.5 MB` to `3,853.9 MB`), with zero errors across both live and background workers.

Re-running `bench62_v5` under the Hybrid stack also pushed the automated score to a new high of 108 out of 112 (84/88 core plus 24/24 on A7–A18 TTS pronunciation, zero forbidden calls, 89.0 ms Kokoro baseline, 156.5 ms video cadence, and 4.1 ms barge-in stop), and the pytest suite climbed to 177 passing checks on `strix1`. Only three non-TTS prompts dropped points: `#2` emitted a short filler sentence before a weather call, `#3` ran 15 words on a strict word limit, and `#43` ran 89 words.

One setup snag is worth sharing if you're packaging FastFlowLM with systemd on Arch or Omarchy. An unprivileged `systemd --user` manager often inherits an 8 MB hard `RLIMIT_MEMLOCK` cap even after you add `unlimited` to `/etc/security/limits.d/99-amdxdna-memlock.conf`, which causes `flm serve` to fail during `mmap`. Keeping `strixlive.service` as a user unit and installing `strixlive-npu.service` as a system unit with `User=ian` and `LimitMEMLOCK=infinity` (documented in `docs/STRIX_HALO_SETUP.md`) fixes it cleanly.

And to be clear about the limits: on a quiet, single text-only turn with nothing else running in the background, Hybrid doesn't make replies any faster, because primary STT, the 35B brain, TTS, and `AvatarForcing` still live on the iGPU. The real payoff is headroom during busy concurrent calls. Custom consented webcam performer takes and a cleaner solo voice reference clip are also still on my list before refreshing Amanda's expression bank, and `amd_verified` stays `false` until a full live audio-video call capture is archived on disk.

## Sources

- [StrixLive repository on GitHub](https://github.com/itrimble/strixlive)
- [StrixLive project showcase and live benchmark summary](https://strixlive.remnantsecurity.com/)
- [XDNA2 NPU sidecar & 3-chip soak report (`2026-12-21-xdna2-npu-soak.md`)](https://github.com/itrimble/strixlive/blob/main/docs/benchmarks/2026-12-21-xdna2-npu-soak.md)
- [Strix Halo setup guide including FastFlowLM and systemd units](https://github.com/itrimble/strixlive/blob/main/docs/STRIX_HALO_SETUP.md)
