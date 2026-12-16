# Port plan

Halo Live keeps SparkLive's Python product surface and replaces Glitter. The recommendation and the citations are in `RESEARCH.md`. This file is the architecture to build, including the parts that are still untested on AMD.

Kokoro and Parakeet now have code paths in `halolive.engine`. They have not been executed inside this repository on AMD. The times in `STRIX_TEST.md` sections 5 and 6 are from independent scripts on strix1 on 2026-12-13. FlashHead's benchmark has not produced a number. "Expected" below means a pass/fail gate or a published number from somewhere else.

## Architecture

Two or three processes, same shape as SparkLive:

```
browser  --WebRTC/WS-->  SparkLive gateway :8790   (vendored, unchanged)
                              |
                              | HTTP SAL1 + /v1/live/*
                              v
                         halolive engine :8791
                              |
                              | OpenAI-compatible SSE
                              v
                         mind server (already running; not this repo)
```

| Process | Code | First backend | Later backend |
|---|---|---|---|
| Gateway, bridge, studio, web UI | `third_party/sparklive/` at SparkLive v0.4.1 | Point `--glitter-url` at Halo Live | Same |
| Engine | `halolive/engine/` | `mock` or `cpu`: synthetic SAL1, barge-in, no weights | `rocm`: PyTorch models, one at a time |
| Mind | `halolive/mind/` and the vendored `custom` provider | Any `POST /v1/chat/completions` | llama.cpp, vLLM, Ollama, or another local server on either box |

The engine interface is `EngineBackend` in `halolive/engine/interface.py`: `health`, `speak`, `barge_in`, `next_chunk`, `transcribe`. `next_chunk` returns SAL1 (`SAL1` magic, little-endian flags / rgb length / pcm length, then 512×512 RGB24 and 44.1 kHz s16le). The vendored gateway already unpacks that header.

`mock` and `cpu` implement the contract with a solid-color face and a tone. `lip_sync` and `amd_verified` stay false. `rocm` returns health, including a torch/HIP probe, and answers inference with HTTP 501. A probe that finds `torch.version.hip` is not a model run.

MOAT and HIPIFY stay off this critical path. They translate CUDA source. Glitter's realtime path is SM121 NVFP4, CUTLASS SM120 block-scaled GEMM, and TensorRT 10.13 plans. After a PyTorch model has a measured chunk time on the Strix box, a remaining plain-BF16 CUDA kernel can go through AMD's `moat-cuda-to-rocm` skill. A HIP compile of all of Glitter is not a milestone.

## Two boxes

Each machine is a Ryzen AI Max+ 395, Radeon 8060S, gfx1151, 128 GB unified memory. One iGPU is one compute pool. Splitting processes across the two machines keeps voice and video from taking turns on the same GPU. It does not split one diffusion network across both GPUs.

| Box | Role | Listens |
|---|---|---|
| A | Gateway, ASR, TTS, and the mind if the mind is local | `:8790` gateway, `:8791` voice/ASR engine |
| B | Video engine only | `:8791` video, reached from A |

The first single-box profile is box A with mock video (the synthetic face) plus a real mind, so the conversation loop can be proven before FlashHead is loaded. The studio's LTX-2.5 and Qwen-Image jobs stay on whichever box is idle, load for the job, and unload. They are not resident next to the live face.

## Per-model backends

| Role | First implementation | Weights | Status in this repo |
|---|---|---|---|
| Mind | OpenAI-compatible HTTP. Ian's existing local server. llama.cpp Vulkan is the published fast path on this APU for similar MoE models; Atlas (AGPL-3.0) can stay a separate process. SparkQwen's SM121 kernels are not ported. | Whichever server is already up | Client tested against a fake SSE server. No model bundled. |
| Ears | NVIDIA Parakeet via NeMo/PyTorch on ROCm (`device` `cuda:0`, which is HIP on ROCm). ha-voice-rocm already loads `nvidia/parakeet-tdt-0.6b-v3` on gfx1151 and says it needs about 2 GB. Confirm the checkpoint matches SparkLive's "unified English 0.6B" pack. | Download on the Strix box | Skeleton only. `transcribe` on `rocm` returns 501. |
| Voice | Fish Speech S2-Pro in Fish's ROCm image, or Kokoro, which ha-voice-rocm uses beside Parakeet. Drama 3 stays a later experiment: Fish's install page says the checkpoint is NVIDIA-only (no ROCm). | S2-Pro or Kokoro | Skeleton only. Synthetic PCM on `mock`/`cpu`. |
| Face | SoulX-FlashHead 1.3B PyTorch, attention via SDPA, dtype bf16 or fp16. Upstream pins `flash_attn` and CUDA wheels; those are replaced, not installed. Prefer the Pro weights if the Wan VAE is enough, because the Lite pack's LTX-Video 0.9 VAE is OpenRAIL-M. | HF `Soul-AILab/SoulX-FlashHead-1_3B` plus wav2vec2 | Skeleton only. Solid-color frames, `lip_sync: false`. |
| Scorer | Omitted. | — | Health reports `scorer: false`. |
| Portrait | Skip the model: upload a photo. Qwen-Image 2.1 Turbo is research-license only. The older Apache-2.0 Qwen-Image line is what the Strix ComfyUI toolbox already runs, and only if a generated portrait is actually needed. | None in the default profile | Route not implemented. |
| Filming | LTX-2.5 on demand, or the toolbox's LTX-2.3 until 2.5 has been timed. Idle clips can also be a short real video plate (the MuseTalk-shaped fallback) if FlashHead misses the frame budget. | On demand | Route not implemented. |

## Memory budget (128 GB unified)

These are occupancy targets so a load can be refused before it starts, not measurements from this code.

| Resident set | Basis | Budget |
|---|---|---|
| OS, desktop, GTT carveout | Leave headroom. The ComfyUI toolbox disables mmap because mappings above 64 GB have been slow on gfx1151. | Keep a recorded free margin; `STRIX_TEST.md` prints it before any model load. |
| Parakeet 0.6B | ha-voice-rocm: about 2 GB | 3 GB with runtime |
| S2-Pro or Kokoro | Fish's S2-Pro floor is 24 GB on their page; Kokoro is the smaller alternative | 24 GB if S2-Pro, a few GB if Kokoro |
| FlashHead 1.3B bf16 | Glitter's NVFP4 footprint is 1.09 GiB on GB10. A bf16 DiT plus VAE and activations is larger. No Strix measurement exists. | Plan 16 GB and record the real peak |
| Drama 3, if it is ever tried | Glitter measured 19.53 GiB NVFP4. Fish's floor is 48 GB at FP8. A dense reading of "4× a 4-bit pack" is about 78 GB and is an estimate, not a measurement. | Do not load it beside video until the others have peaks |
| LTX-2.5 / Qwen-Image | SparkLive's GB10 build peak for the whole presence profile is 61 GiB, with those models loaded on top of the live set | Load, run, unload. Never beside a live call on the same GPU |
| Mind | External. A 30B-A3B Q4 model on this APU is on the order of 20 GB of weights in the published llama.cpp runs. | Runs in the other process. If it shares a box with video, subtract it from the free margin first. |

SparkLive's GB10 `presence` profile is 43 GiB at rest because the weights are NVFP4. This plan's first resident set is intentionally smaller: ASR + a small or mid TTS + FlashHead, with the mind elsewhere.

## Performance gates

No fps is claimed for gfx1151.

| Gate | Pass | Published context, other hardware |
|---|---|---|
| Conversation loop | A text turn against the local mind returns tokens, `speak` queues a chunk, `barge_in` drops it. Media may be synthetic. | Tested on the CPU VM in `tests/`. |
| ASR | One utterance, model name and device recorded, wall time recorded. | No gfx1151 millisecond number found. ha-voice-rocm only states that it runs and the memory ballpark. |
| Voice | Time to first audio and realtime factor for a short line, model name recorded. | Drama 3 on GB10, from SparkLive: 12.5 ms/frame. That number is NVFP4 on SM121. |
| Face | One 24-frame, 512×512 chunk. Pass for live playback is under 960 ms (24 frames at 25 fps). Record diffusion time and VAE time separately. `lip_sync` stays false in the health JSON until a person watches a clip and a timestamped note says the mouths match. | GB10, SparkLive README: 424 ms for this chunk with NVFP4 kernels. Glitter README: BF16 on GB10, still their CUDA graphs, 517.2 ms. FlashHead's own card quotes RTX 4090 / 5090 only. |
| If the face misses 960 ms | Keep the chunk time in the report and switch the live face to a lighter plate-based mouth (MuseTalk-class) only after that model has its own timed run. LongCat-Video-Avatar on this APU took 62 minutes for 81 frames (TheRock discussion 5635, 2026-06-04). Completion is not the live gate. | — |

## Milestones

1. **Done in this repo, CPU only.** Engine interface, SAL1, mock and cpu media, ROCm skeleton that refuses inference, OpenAI-compatible mind client, compose files, `bin/install-strix.sh`, `STRIX_TEST.md`, tests in `tests/`.
2. **On a Strix box.** `STRIX_TEST.md` sections 1–3: driver, PyTorch sees gfx1151, health from the `rocm` backend is 501 for `speak`. Still no model.
3. **Ears, then voice.** Parakeet one utterance. Then S2-Pro or Kokoro, one line. Record times. Drama 3 is attempted only if Fish's PyTorch path loads with FP8 experts forced off, and a failure is an expected result, not a bug in the skeleton.
4. **One FlashHead chunk.** SDPA, bf16 or fp16, the 960 ms gate. This is the first time `lip_sync` could become true, and only with a written observation.
5. **Wire the vendored gateway** at `--glitter-url http://127.0.0.1:8791` and run one browser session against synthetic media, then against real media if milestone 4 passed.
6. **Second box** for video once a single box is compute-bound. Mind stays on its current server.
7. **Optional.** A plain BF16 kernel that shows up hot in the chunk profile, ported with `moat-cuda-to-rocm` and re-timed on gfx1151. Studio filming with LTX, photo upload already covers portraits.

## What this tree will not do

- Ship weights, `.glit` packs, or TensorRT plans.
- Report `amd_verified: true` or `lip_sync: true` from the backends in this commit.
- Vendor Glitter or Atlas.
- Treat a HIP compile, a CPU test, or a MOAT wave32 result from a different Radeon as a Strix result.
