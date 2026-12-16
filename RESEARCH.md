# Halo Live research

Date of this note: 2026-12-13. Pins read in full enough to map the stack:

- [Enntity/sparklive](https://github.com/Enntity/sparklive) **v0.4.1**, commit `d31b9269f606062ad4ede11b77c57d068ff067bc` (2026-12-13). Vendored under `third_party/sparklive/`.
- [Enntity/glitter](https://github.com/Enntity/glitter) `main`, commit `be4626072af57e5a4ba064aa7eb0d1728931f613` (2026-12-13). README says the last tag is v0.3.0 and `main` is ahead of it. Not vendored.

No command in this repository was run on an AMD GPU. Figures below are quoted from the cited pages. Where a number is an estimate from a bit-width, it is labeled as an estimate.

## Recommendation

**Hybrid (c).** Keep SparkLive's Apache-2.0 gateway, bridge, studio, web UI, and SDKs. Replace Glitter with a new engine: PyTorch on ROCm for the models that already have a PyTorch implementation, and an OpenAI-compatible HTTP mind (the local server already running on the Strix boxes, or llama.cpp). Do not adopt another avatar project as the whole product, and do not try to HIP-translate Glitter as the first step.

[AMD MOAT](https://github.com/AMD-Ecosystem/moat) (Migration Orchestration via Automated Translation) is a real, MIT-licensed AMD project that ports CUDA **source** to HIP and then requires that project's tests to pass on AMD GPUs ([Jeff Daily, ROCm blog, 2026-12-11](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html)). It does not change the recommendation. Glitter's realtime numbers come from SM121 NVFP4 kernels, CUTLASS SM120 block-scaled GEMM, and TensorRT 10.13 `.plan` files. A CUDA-to-HIP header does not recreate those on gfx1151. MOAT belongs later, on a Strix machine, and only for a BF16 kernel that is still ordinary CUDA after a PyTorch path has been timed. See [MOAT](#moat).

## What is portable

SparkLive is two processes.

| Piece | Where | Hardware tie |
|---|---|---|
| Gateway, WebRTC/WebSocket, studio, minds, web UI, SDKs | `gateway/`, `bridge/`, `studio/`, `web/`, `sdk/` | HTTP and media. The gateway is started with `--glitter-url` (default `:8791`). Minds already include provider `custom`: any OpenAI-compatible `/v1/chat/completions` ([`bridge/minds.py`](third_party/sparklive/bridge/minds.py), [`bridge/adapters.py`](third_party/sparklive/bridge/adapters.py)). |
| Engine | Glitter `glitter serve-avatar` / `serve-presence` | C++20/CUDA, one process, one CUDA context. Built with `-DGLITTER_CUDA_ARCH=120f` ([`deploy/Dockerfile.glitter`](third_party/sparklive/deploy/Dockerfile.glitter)). |

The gateway pulls sample-locked **SAL1** chunks: 16-byte header (`SAL1`, flags, rgb length, pcm length) then 512×512 RGB24 and 44.1 kHz s16le PCM. That layout is implemented in Glitter `src/avatar_server.cpp` and parsed in `gateway/webrtc_gateway.py`. Halo Live's mock engine speaks the same bytes so the gateway can be pointed at it later. The studio's portrait, LTX, and TensorRT routes are a much larger surface and are not reimplemented in this skeleton.

Glitter's own README (2026-12-13) separates plugins by library:

| Sparkle | Model | TensorRT | cuBLAS / CUTLASS | What would have to be replaced on AMD |
|---|---|---|---|---|
| `drama3` | Fish Audio Drama 3 | Fish DAC `.plan` | cuBLASLt, NVFP4 kernels | The whole voice stack. Fish's own runtime refuses ROCm for Drama 3 (below). |
| `flashhead` | SoulX-FlashHead 1.3B | Wav2Vec2 + LTX-VAE `.plan` | cuBLASLt + CUTLASS SM120 NVFP4 (`cutlass_nvfp4_sm121.cu`, enabled only if CUTLASS has `sm120_blockscaled_mma_builder.inl`) | DiT, audio encoder, VAE. |
| `parakeet` | NVIDIA Parakeet 0.6B | FastConformer `.plan` | C++ RNNT around it | The acoustic net. The C++ decoder is ordinary C++. |
| `sparkscore` | d3-ultra 27B | none | cuBLASLt, NVFP4/GDN CUDA | Optional. Skip until voice and video are timed. |
| `sparkqwen` | Qwen4-35B-A3B | none | hand-written SM121 NVFP4/MXFP8 CUDA | Do not port. Call an OpenAI-compatible server. |
| `inkling` | Inkling 2 Mini | none | same class of NVFP4 CUDA | Not the mind for this project. |
| `ltx25`, `ltx23` | LTX-2.x | VAE `.plan` | cuBLAS | On-demand filming. Load only while building an avatar. |
| `ltx25_enc` | Gemma prompt encoder | none | cuBLAS | Same, on demand. |
| `qwen_image` | Qwen-Image 2.1 Turbo | VAE `.plan` | cuBLAS, NVFP4 kernels | On demand. A photo upload skips it. |
| `qwen` | Qwen2.5/3 | none | pure CUDA | Superseded for the mind by an external server. |

`src/cuda/kernels_sm121.cu` guards the NVFP4 GEMV path with `__CUDA_ARCH__ >= 1200` and uses CUDA fp8/bf16 types. `CMakeLists.txt` sets the default architecture to `120f` ("SM120 + SM121 GB10") and looks up `libnvinfer`. `src/display_carveout.cpp` talks to `/dev/nvidia0` and the GB10 PCI id. Those files are the NVIDIA engine. The HTTP server, scheduler ideas (one process, preempt live audio), and the SAL1 contract are the ideas worth keeping.

SparkLive's measured DGX Spark profile, from the v0.4.1 README, quoted here so the AMD plan has a bar and not a guess:

| What | GB10 figure in the SparkLive README |
|---|---|
| Voice, Drama 3 NVFP4 | 12.5 ms/frame, 3.7× realtime; 72 ms to start a cached line |
| Video, FlashHead 1.3B NVFP4 | 424 ms per 24-frame chunk (0.96 s of video): 285 ms diffusion + 139 ms decode |
| Parakeet | 39 ms for 1 s of speech, 60 ms for 1.7 s, warm, over HTTP |
| SparkScore | 173–179 ms for three questions |
| Memory, `presence` | 43 GiB at rest, 61 GiB while building an avatar |
| Memory, `single-box` | 72 GiB at rest, 97 GiB peak |

Glitter's README adds plugin footprints on the same machine: Drama 3 NVFP4 19.53 GiB, FlashHead NVFP4 1.09 GiB and 430–492 ms / 24 frames, Parakeet about 1.3 GiB private, SparkScore 18.11 GiB, SparkQwen 21.23 GiB. The same README's BF16 FlashHead chunk on GB10, still with their CUDA graphs, is 517.2 ms (46.4 fps). That BF16 number is a GB10 kernel number, not a PyTorch-on-Strix number.

## MOAT

MOAT is AMD's, MIT-licensed, and it is not an NVIDIA project. The name means Migration Orchestration via Automated Translation. The control plane is [github.com/AMD-Ecosystem/moat](https://github.com/AMD-Ecosystem/moat). Jeff Daily's ROCm blog post on 2026-12-11 is the primary description: [MOAT: Porting 100+ CUDA Projects to ROCm with AI Agents](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html). Phoronix covered the same post the same day: [AMD's MOAT Is Using AI Agents To Port NVIDIA CUDA Programs To ROCm/HIP](https://www.phoronix.com/news/AMD-MOAT-AI-Porting-CUDA-Code).

What it does, from that blog and the repository README, as read on 2026-12-13:

- Agents (Claude Code or Codex) screen a CUDA repo, write a HIP port on a fork, and run **that project's own tests** on AMD GPUs. A person approves anything that goes upstream.
- As of 2026-11-30: 127 ports whose tests passed on AMD GPUs, 119 upstream pull requests, 38 merged or landed. Examples named in the blog include FAISS, COLMAP, k2, and PyTorch3D.
- Two port shapes. A CMake project gets `enable_language(HIP)` and a header that `#define`s `cudaMalloc` to `hipMalloc`. A PyTorch extension uses PyTorch's hipify and then fixes what hipify misses. The median diff is about 500 lines.
- A compile is not a result. A gate is "the project's tests passed" on wave64 (Instinct MI200/MI300/MI350, 64-lane), wave32 (Radeon RX 7000 and RX 9000, 32-lane), and Windows. The blog's hardware list also includes "an AMD Ryzen AI Max laptop on Windows", so Strix-class hardware is in the fleet. A green wave32 cell means some 32-lane GPU passed, which can be an RX 7000 rather than gfx1151.
- The README's project table, fetched 2026-12-13, has no row for Glitter, SparkLive, TensorRT, or CUTLASS.

RDNA, including gfx1151, is wave32, the same width as a CUDA warp. The blog says the wave64 gate is where hard-coded 32-lane bugs show up most often. That particular bug is a weaker reason to expect a port of ordinary CUDA to fail on Strix Halo than on an MI300. It is not a reason NVFP4 starts working.

A separate HIP port by the same author, [RXMesh PR 73](https://github.com/owensgroup/RXMesh/pull/73) (opened 2026-06-05), reports 25/25 tests on a Radeon 8060S (gfx1151, Windows 11). That is evidence HIP tests can pass on this APU for a mesh library. It is not a result for Glitter.

Why MOAT does not port this engine:

1. **NVFP4 and SM121 intrinsics.** Glitter's fast path is Blackwell packed FP4 (`e2m1`, block scales, `__CUDA_ARCH__ >= 1200`). gfx1151's documented fast matrix type in the Strix ComfyUI toolbox is BF16; that toolbox leaves FP8 unloaded by default because BF16 is the native matrix path ([kyuz0/amd-strix-halo-comfyui-toolboxes](https://github.com/kyuz0/amd-strix-halo-comfyui-toolboxes), read 2026-12-13). HIP name-mapping does not add NVFP4 tensor-core instructions to RDNA 3.5.
2. **TensorRT plans.** `libnvinfer` engines are serialized for one GPU and one TensorRT version. SparkLive's README says the packs are built for GB10 with TensorRT 10.13 and another GPU needs them rebuilt. There is no ROCm loader for those `.plan` files. The acoustic encoder, the DAC, and the VAE in the live loop are plans, not CUDA files an agent can rename.
3. **CUTLASS SM120 block-scaled GEMM** is selected by the presence of an NVIDIA header, `sm120_blockscaled_mma_builder.inl`. Composable Kernel and hipBLASLt are different APIs and different weight layouts. The `.glit` NVFP4 packs would have to be re-quantized even if a GEMM library existed.
4. **The tests MOAT knows how to trust do not measure this product.** Glitter's host `make test` is a CPU smoke test (the README says about 2.5 s on macOS). The avatar numbers live in GB10 receipts. MOAT would, if it accepted the repo, be able to report "the CPU tests still pass" or "a HIP compile failed". Neither is a 25 fps face.
5. **The blog's own decline bucket** includes projects "whose dependencies need additional AMD enablement first". TensorRT, CUTLASS SM120, and NVFP4 are that kind of dependency.

ZLUDA and HIPIFY are different tools. HIPIFY is the source translator MOAT already uses for PyTorch extensions ([same blog](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html)). ZLUDA is a CUDA driver shim AMD funded and later released; it is not a TensorRT runtime and it does not implement SM121 NVFP4. Pointing either one at `glitter serve-presence` does not produce the live stack.

The useful remainder: after a PyTorch model is timed on the Strix box, any hot loop that is still plain BF16 CUDA (no PTX for `sm_120`, no TensorRT) is a fair input to AMD's [`moat-cuda-to-rocm` skill](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html) (`npx skills add amd/skills --skill moat-cuda-to-rocm`). Validation still has to happen on the Strix machine, and a wave32 pass on a different Radeon does not count. Filing a MOAT port request for Glitter is optional; this repository does not file one.

## gfx1151 and the runtimes

Strix Halo (Ryzen AI Max+ 395, Radeon 8060S) is `gfx1151`, RDNA 3.5, 128 GB unified LPDDR5X. Published bandwidth figures, which are about the memory bus and not about FlashHead:

- Theoretical peak is stated as 256 GB/s (256-bit, 8000 MT/s) in [llama.cpp issue 24438](https://github.com/ggml-org/llama.cpp/issues/24438) and in [lhl/strix-halo-testing](https://github.com/lhl/strix-halo-testing/blob/main/llm-bench/README.md).
- lhl's README (accessed 2026-12-13; the writeup describes Framework Desktop systems on kernel 6.15 and a TheRock/ROCm 7 nightly) reports about 215 GB/s achieved out of that 256 GB/s.
- A later llama.cpp note on the same issue, from an AMD engineer on 2026-06-12, reproduced a gap on gfx1151 with ROCm 7.2.1: Qwen3 35B-A3B Q8_0 token generation about 52 tok/s on Vulkan and about 46 tok/s on HIP. The original report on that issue had HIP at 33.7 tok/s and Vulkan at 49.5. These are language-model numbers.

ROCm and PyTorch, as published:

- The Ryzen/Radeon support matrix for **ROCm 7.2.1** lists gfx1150 and gfx1151, including the Ryzen AI Max+ 395, and PyTorch 2.9.1 on Python 3.12 as production support. The matrix says only FP16 has been officially validated ([Linux support matrices](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html), accessed 2026-12-13).
- AMD's current PyTorch install page also offers a newer wheel line: `torch[device-gfx1151]==2.15.0+rocm10.2.0` from `https://stable.repo.amd.com/rocm/whl-next/`, and the image `rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0` ([Install PyTorch for ROCm](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?fam=ryzen&gfx=gfx1151&gpu=amd-ryzen-ai-max-pro-395&i=pip&os=linux&pytorch-ver=2.15.0&rocm-ver=10.2.0&w=compute), accessed 2026-12-13). The same page says PyTorch before 2.14 can under-run hipBLASLt on Ryzen AI MAX, with `TORCH_BLAS_PREFER_HIPBLASLT=1` as the workaround.
- The `rocm/pytorch` Docker description says gfx1151/gfx1150 images exist as of ROCm 7.1 ([Docker Hub](https://hub.docker.com/r/rocm/pytorch), accessed 2026-12-13).

`HSA_OVERRIDE_GFX_VERSION` is a compatibility shim for stacks that lack native gfx1151 code objects. ROCm 7.1 and later, and the gfx1151 wheels above, are published as native. This repo's compose file leaves the variable empty. Setting `11.0.0` (pretend gfx1100) is a last resort on an old stack, and it is untested here. [ndom91/ha-voice-rocm](https://github.com/ndom91/ha-voice-rocm) sets `11.5.1` for Strix Halo on ROCm 7.1.1; that value matches the native ISA string rather than substituting another chip.

ONNX Runtime's ROCm Execution Provider was removed in 1.23; the docs say ROCm 7.0 was the last official build and tell users to move to MIGraphX ([ROCm Execution Provider](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html), accessed 2026-12-13). HIP EP v0.5.3 documents Strix Halo, and the published Python wheels described there are a Windows package ([HIP EP overview](https://rocm.github.io/hip-ep/docs/), accessed 2026-12-13). The Linux path for these models is PyTorch ROCm, not that Windows EP.

Unified-memory notes that showed up in real Strix runs of *other* video models, and that `STRIX_TEST.md` records rather than assumes:

- [TheRock discussion 5635](https://github.com/ROCm/TheRock/discussions/5635) (2026-06-04, LongCat-Video-Avatar 1.5 on a 128 GB Max+ 395): use SDPA; FlashAttention and SageAttention are CUDA-only there; turn block-swap off because both sides of the swap are the same memory; the author set `ROCBLAS_USE_HIPBLASLT=1`, `HSA_ENABLE_SDMA=0`, `HSA_USE_SVM=0`, `TORCH_ROCM_AOTRITON_ENABLE_CACHE=1`, and said `HSA_USE_SVM=0` had mattered for Wan VAE decode. They had not isolated which variables this model required.
- The ComfyUI toolbox uses `--disable-mmap` because mapping above 64 GB has been very slow on gfx1151 ([same kyuz0 repo](https://github.com/kyuz0/amd-strix-halo-comfyui-toolboxes)).

## Each SparkLive model

| Model | What SparkLive ships | A ROCm-shaped path | Evidence on gfx1151 | License, short |
|---|---|---|---|---|
| Fish Audio Drama 3 | NVFP4 Glitter plugin + TensorRT DAC | Fish's runtime: **NVIDIA only**. Docs say no CPU, MPS, or ROCm, and no `--compile`. Floor 48 GB at FP8. Env `FISH_DRAMA3_FP8_EXPERTS` and `FISH_DRAMA3_CUDA_GRAPH` are CUDA switches. | None found. | [Fish Audio Community License 1.0](https://github.com/fishaudio/fish-speech/blob/main/LICENSE) (updated 2026-10-13): research and non-commercial; commercial use while annual revenue is under USD 500,000; a hosted TTS service needs a separate license. |
| Fish Speech S2-Pro | Not what SparkLive serves. The same Fish codebase. | Official ROCm Docker, `compose.rocm.yml`, SDPA via AOTriton. Verified on RDNA4 (gfx1201, Radeon AI PRO R9700, ROCm 7.2.3). The page says RDNA3 (gfx1100/gfx1101) should also work. | gfx1151 is RDNA 3.5 and is not in that sentence. Untested by us. | Same community license for the codebase; Fish's install page says S2-Pro weights remain under the Fish Audio Research License. Read the checkpoint license before use. |
| Kokoro (not in SparkLive) | — | A small TTS used beside Parakeet. | [ha-voice-rocm](https://github.com/ndom91/ha-voice-rocm) says the author is daily-driving Parakeet v3 and Kokoro on gfx1151. No latency figure in that README. | Check the Kokoro license before relying on it. It is a stand-in voice, not Drama 3. |
| SoulX-FlashHead 1.3B | NVFP4 DiT + TensorRT Wav2Vec2 + TensorRT LTX-VAE | Upstream is PyTorch 2.7.1+cu128, `flash_attn==2.8.0.post2`, optional SageAttention ([HF card](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B), fetched 2026-12-13). On ROCm the attention path that has actually been used for video models on this APU is PyTorch SDPA (TheRock 5635). | No FlashHead fps on Strix Halo found. HF card, vendor hardware: Lite 96 fps or three concurrent 25+ fps streams on one RTX 4090; Pro 10.8 fps on one RTX 4090, or 25+ fps on two RTX 5090. | DiT and wav2vec2 and the Wan VAE: Apache-2.0. **LTX-Video-0.9 VAE: OpenRAIL-M.** The card says the Lite variant must keep that VAE under OpenRAIL-M, and the Pro variant (Wan VAE only) is Apache-2.0 throughout. SparkLive ships Lite and tells users the decoder is research-only. |
| Parakeet 0.6B | TensorRT FastConformer + C++ RNNT | NeMo/PyTorch. The ha-voice stack loads `nvidia/parakeet-tdt-0.6b-v3` with `PARAKEET_DEVICE=cuda:0` on ROCm and says it needs about 2 GB. SparkLive's pack is "unified English 0.6B"; confirm it is the same checkpoint before comparing. | Runs, in that community stack, on gfx1151. No millisecond figure found for this GPU. | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) (modified 2025-10-24): commercial use is allowed. SparkLive's table says the same. |
| SparkScore d3-ultra | 27B NVFP4 CUDA | No ROCm port found. | None. | Apache-2.0 for the Enntity code. Skip in the first engine. |
| LTX-2.5 22B | NVFP4, on demand | PyTorch or ComfyUI. The Strix toolbox ships **LTX-2.3**, BF16 or Q6_K GGUF, and says 128 GB is recommended. It does not ship 2.5. | No LTX-2.5 timing on gfx1151 found. LTX-2.3 in that toolbox is a batch video workflow, not a 25 fps face. | [LTX-2.x Community License](https://ltx.io/model/license): code Apache-2.0; weights free, including commercially, under USD 10,000,000 annual revenue, then a paid license. A competing-product clause is in the license. |
| Qwen-Image 2.1 Turbo | NVFP4, on demand | The Strix toolbox ships **Qwen Image** (2512 / Edit 2511) in BF16, FP8, and GGUF, which is an older line. | No 2.1-Turbo timing found. | SparkLive: **Qwen Research License, research and evaluation only.** [ki-heimlabor's license table](https://ki-heimlabor.de/en/licenses/) (checked by them on 2026-10-22) puts Qwen-Image and Qwen-Image-2512 under Apache-2.0 and Qwen-Image-2.1 under the research license. A photo upload avoids this model. |
| Qwen4-35B-A3B mind | NVFP4 SparkQwen, 62.3 tok/s K=1 on GB10 per Glitter's README | Do not port the kernels. llama.cpp Vulkan or ROCm, or Enntity Atlas, or whatever server is already OpenAI-compatible. | Published **other** MoE rates on this APU, not this checkpoint: about 88 tok/s short-prompt decode for a Qwen3-Coder-30B-A3B Q4 in [tahircengiz/strix-halo-llm-benchmarks](https://github.com/tahircengiz/strix-halo-llm-benchmarks); about 46–52 tok/s for Qwen3 35B-A3B Q8 in llama.cpp issue 24438; Atlas README (retrieved 2026-12-13) states 28.3–28.6 tok/s for Qwen3.8-27B NVFP4 on a Max+ 395 under ROCm 7.13. | Qwen4-35B-A3B as cited by SparkLive: Apache-2.0. Atlas is AGPL-3.0; run it as a separate server, do not vendor it into this Apache tree. |

A BF16 Drama 3 weight estimate, labeled as such: Glitter measured 19.53 GiB for the NVFP4 pack. Four times a 4-bit pack is about 78 GiB if the whole pack were 4-bit weights. Fish's published floor is 48 GB at FP8. Either way it crowds a 128 GB box that also has to hold video activations, the OS, and a GTT carveout. That is why the first voice to try is S2-Pro or Kokoro, and Drama 3 waits on a measurement.

## Other talking-avatar projects

| Project | What it is | Realtime face, as published | Listens / barge-in | AMD evidence found | License |
|---|---|---|---|---|---|
| SparkLive + Glitter | The reference product | 25 fps class on GB10, numbers above | Yes | None. DGX Spark only. | Apache-2.0 code. Models separate. |
| [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) | Modular avatar chat, including MuseTalk and, since 0.6.0 (2026-04), FlashHead. Barge-in in 0.6.0. | They describe a ~2.2 s average response. FlashHead is "GPU-intensive", concurrent limit 1. | Yes | Docker is CUDA 12.8 and the NVIDIA container runtime ([docs](https://humanaigc-engineering.github.io/OpenAvatarChat/en/getting-started/docker.html)). No ROCm doc found. | Apache-2.0. FlashHead's LTX VAE terms still apply if that handler is used. |
| [LiveTalking](https://github.com/lipku/LiveTalking) | WebRTC avatar with Wav2Lip, MuseTalk, interruption, idle clips | Their table: wav2lip256 60 fps on an RTX 3060; MuseTalk 42 fps on a 3080 Ti, 72 fps on a 4090. Bar is ≥25 fps. | Yes | No ROCm report found. | Apache-2.0. A paid commercial edition exists beside it. |
| [MuseTalk](https://github.com/TMElyralab/MuseTalk) | Lip-sync inpaint on a real video plate | LiveTalking's NVIDIA numbers above. A 2026-08-26 guide says the official install is CUDA-oriented and MMCV makes a ROCm port harder ([local-talking-video-avatar-guide](https://github.com/aaitor/skill-video-studio/blob/main/local-talking-video-avatar-guide.md)). | A model, not a full assistant | No confirmed gfx1151 run found. | MIT code; weights "for any purpose, even commercially"; other bundled models (Whisper, VAE, HDTF) have their own terms. |
| [LivePortrait](https://github.com/KlingAIResearch/LivePortrait) and [LivePortrait-AMD](https://github.com/thebestryan/LivePortrait-AMD) | Driving-video face animation, not audio-driven lip-sync | Not a conversational loop | No | Humans mode on ROCm is the point of the AMD fork. Animals mode stays NVIDIA because of X-Pose kernels. A 2025-01-31 discussion reports an RX 6800 XT ([discussion 482](https://github.com/KlingAIResearch/LivePortrait/discussions/482)). No Strix fps found. | LivePortrait's code is MIT; the AMD fork says bundled InsightFace weights can be non-commercial unless replaced. |
| [LatentSync](https://github.com/bytedance/LatentSync) | Diffusion lip-sync | Offline-quality, not a known 25 fps Strix path | No | Issue [#240](https://github.com/bytedance/LatentSync/issues/240) (2025-05-04) asks about ROCm and, as fetched, has no resolution. | Apache-2.0 code, per the 2026-08-26 guide. |
| [Duix-Avatar](https://github.com/duixcom/Duix-Avatar) | Talking-avatar product | Not established here as a 25 fps gfx1151 pipeline | Not established | No ROCm report found in this search. | [DUIX.COM Community License](https://github.com/duixcom/Duix-Avatar/blob/main/LICENSE): a commercial license is required above 1,000 monthly active users. |
| LongCat-Video-Avatar 1.5 via ComfyUI | Audio-driven video, one reported Strix run | **Not realtime.** 81 frames (~3.2 s at 25 fps) took 62 minutes of sampling plus 29 s of VAE decode, peak about 29–30 GB ([TheRock 5635](https://github.com/ROCm/TheRock/discussions/5635), 2026-06-04). | No | This is the concrete "a big talking-video model can finish on gfx1151" datapoint. It is also the concrete "finishing is not 25 fps" datapoint. | See the Meituan/LongCat license before use. |
| [Enntity/atlas](https://github.com/Enntity/atlas) | LLM engine with a Strix HIP backend. Not an avatar. | n/a | n/a | README states a measured Strix path (see the mind row). | AGPL-3.0. Separate process only. |
| MOAT | CUDA-to-HIP factory. Not an avatar. | n/a | n/a | Wave32 fleet includes Radeon and a Ryzen AI Max laptop. Glitter is not in the project table. | MIT for the tool. Ports stay under the upstream license. |

SadTalker and Hallo turned up as older talking-head models with no gfx1151 report in this search. They are omitted from the shortlist on that basis.

## Why the other two options lose

**(a) Adopt an existing AMD project.** Nothing in the table is a local, interruptible, lip-synced face plus an expressive voice plus a pluggable mind on gfx1151. OpenAvatarChat and LiveTalking are the closest products and their documented GPU path is NVIDIA. LivePortrait-AMD runs on ROCm and does not take audio. LongCat finishes on Strix Halo and is about a thousand times too slow for a live call (62 minutes for 3.2 seconds, their single run). ha-voice-rocm shows Parakeet and Kokoro can be daily drivers on this APU, which is an ears-and-voice datapoint, not a face.

**(b) Port Glitter's engine onto HIP and keep everything else.** The Python half should be kept. The C++/CUDA half should not be the thing that is translated first. The realtime margin on GB10 is the NVFP4 kernels and the TensorRT plans. MOAT and HIPIFY translate CUDA source; they do not supply those devices. A translated tree that compiles, or that passes Glitter's CPU tests, would still be an unmeasured face.

**(c) Hybrid, this repo.** The vendored Python stack stays the product surface. `halolive.engine` is a backend interface with `mock` and `cpu` synthetic media (tested here) and a `rocm` skeleton that reports a torch/HIP probe and refuses inference. The mind is `POST /v1/chat/completions`. Model choice, memory, and the order of experiments are in `PORT_PLAN.md`. Commands for the two Strix boxes are in `STRIX_TEST.md`.

## Sources

Accessed 2026-12-13 unless a date is in the title.

- SparkLive v0.4.1 README, Glitter README, and the trees pinned above.
- Jeff Daily, [MOAT blog](https://rocm.blogs.amd.com/software-tools-optimization/moat-agent-ports/README.html), 2026-12-11.
- [AMD-Ecosystem/moat](https://github.com/AMD-Ecosystem/moat) README.
- [Phoronix on MOAT](https://www.phoronix.com/news/AMD-MOAT-AI-Porting-CUDA-Code), 2026-12-11.
- [RXMesh HIP PR](https://github.com/owensgroup/RXMesh/pull/73), gfx1151 25/25 on Windows.
- [ROCm 7.2.1 Ryzen matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html).
- [PyTorch ROCm install, gfx1151](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?fam=ryzen&gfx=gfx1151&gpu=amd-ryzen-ai-max-pro-395&i=pip&os=linux&pytorch-ver=2.15.0&rocm-ver=10.2.0&w=compute).
- [rocm/pytorch Docker](https://hub.docker.com/r/rocm/pytorch).
- [ONNX Runtime ROCm EP removal](https://onnxruntime.ai/docs/execution-providers/ROCm-ExecutionProvider.html).
- [HIP EP](https://rocm.github.io/hip-ep/docs/).
- [Fish Audio install](https://speech.fish.audio/install/) and [Fish Audio Community License](https://github.com/fishaudio/fish-speech/blob/main/LICENSE).
- [SoulX-FlashHead-1_3B model card](https://huggingface.co/Soul-AILab/SoulX-FlashHead-1_3B).
- [LTX-2.x license](https://ltx.io/model/license).
- [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
- [TheRock discussion 5635](https://github.com/ROCm/TheRock/discussions/5635), 2026-06-04.
- [kyuz0/amd-strix-halo-comfyui-toolboxes](https://github.com/kyuz0/amd-strix-halo-comfyui-toolboxes).
- [ndom91/ha-voice-rocm](https://github.com/ndom91/ha-voice-rocm).
- [llama.cpp issue 24438](https://github.com/ggml-org/llama.cpp/issues/24438).
- [lhl/strix-halo-testing llm-bench](https://github.com/lhl/strix-halo-testing/blob/main/llm-bench/README.md).
- [tahircengiz/strix-halo-llm-benchmarks](https://github.com/tahircengiz/strix-halo-llm-benchmarks).
- [Enntity/atlas](https://github.com/Enntity/atlas).
- [OpenAvatarChat](https://github.com/HumanAIGC-Engineering/OpenAvatarChat) and its [CUDA docker docs](https://humanaigc-engineering.github.io/OpenAvatarChat/en/getting-started/docker.html).
- [LiveTalking](https://github.com/lipku/LiveTalking), [MuseTalk](https://github.com/TMElyralab/MuseTalk), [LivePortrait-AMD](https://github.com/thebestryan/LivePortrait-AMD), [LatentSync issue 240](https://github.com/bytedance/LatentSync/issues/240), [Duix-Avatar license](https://github.com/duixcom/Duix-Avatar/blob/main/LICENSE).
- [ki-heimlabor license table](https://ki-heimlabor.de/en/licenses/), their check date 2026-10-22.
