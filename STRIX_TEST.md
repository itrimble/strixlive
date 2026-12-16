# Strix Halo checks

Run these on one Ryzen AI Max+ 395 (Radeon 8060S, gfx1151, 128 GB, Linux). This repository was not executed on that machine. A passing CPU test in `tests/` does not satisfy any section below.

Record the command, the exit code, and the first error line. Do not write `amd_verified: true` into a health payload. The engine refuses to serve if that field is true.

## 0. What "pass" means

| Section | Pass |
|---|---|
| 1. Machine | `rocminfo` prints `gfx1151`. |
| 2. PyTorch | `torch.version.hip` is set and `torch.cuda.is_available()` is true. On ROCm that flag is the HIP device. `get_device_name` mentions the Radeon / gfx1151. |
| 3. Engine | `GET /health` has `"backend": "rocm"`, `"amd_verified": false`, `"lip_sync": false`. Without Kokoro installed, `speak` is HTTP 501. With Kokoro and a HIP GPU, `speak` is HTTP 200 and `lip_sync` is still false. |
| 4. Mind | A reachable OpenAI-compatible server returns tokens. An unreachable URL is HTTP 502, before the voice model runs. |
| 5. Parakeet | `POST /v1/audio/transcriptions` with `nvidia/parakeet-tdt-0.6b-v3` through this repo's NeMo 3.0.0 path (CUDA graphs off). |
| 6. Voice | Kokoro `af_heart` through `POST /v1/live/speak`. Fish stays optional and is not required. |
| 7. FlashHead | `python -m halolive.video.bench_flashhead` prints diffusion and decode times. The 960 ms gate is still unmeasured. |

Sections 5 and 6 below quote the independent strix1 run of 2026-12-13 (commit `9759d990daa21069751957b714d6ffef4e5e0f6d`). That run did not execute this repository's loader. A pass for the new code is a fresh run of the commands in those sections.

## 1. Machine

```bash
uname -a
cat /etc/os-release | head -5
# rocminfo is often /opt/rocm/bin/rocminfo and not on PATH (strix1, 2026-12-13).
ROCMINFO="$(command -v rocminfo || true)"
if [[ -z "$ROCMINFO" && -x /opt/rocm/bin/rocminfo ]]; then
  ROCMINFO=/opt/rocm/bin/rocminfo
fi
"$ROCMINFO" | grep -E 'Name:|Marketing|gfx'
free -h
# GTT / UMA split. The path varies; record whichever exists.
cat /sys/module/ttm/parameters/pages_limit 2>/dev/null || true
cat /sys/class/drm/card*/device/mem_info_vram_total 2>/dev/null || true
getent group video
getent group render
```

Pass: a line containing `gfx1151`.

## 2. PyTorch

Use a venv. Native gfx1151 wheels do not need `HSA_OVERRIDE_GFX_VERSION`. Leave it unset. Set `11.0.0` only if `rocminfo` shows gfx1151 and PyTorch reports no kernel image for it, then write that fact down and rerun.

The Ryzen matrix's production line as of 2026-12-13 is ROCm 7.2.1 with PyTorch 2.9.1. AMD's install page the same day also offers torch 2.15.0+rocm10.2.0. Pick one, record it, and do not mix the two in one venv.

```bash
cd /path/to/halolive
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
# Newer gfx1151 wheel line (install page, 2026-12-13):
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ \
  "torch[device-gfx1151]==2.15.0+rocm10.2.0"
python - <<'PY'
import torch
print("torch", torch.__version__)
print("hip", getattr(torch.version, "hip", None))
print("cuda_is_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    x = torch.ones(4, device="cuda")
    print("sum", float(x.sum()))
PY
```

Pass: hip is not `None`, `cuda_is_available` is true, and the sum is `4.0`. That is a four-element add, not a model.

If the wheel index rejects the pin, use the ROCm 7.2.1 / PyTorch 2.9.1 instructions on the Ryzen support matrix and record the substitution.

## 3. Engine skeleton

From the same venv, after `python -m pip install -e .` or with `PYTHONPATH=.`:

```bash
unset HSA_OVERRIDE_GFX_VERSION
python -m halolive.engine.server --backend rocm --host 127.0.0.1 --port 8791
```

In another shell:

```bash
curl -sS http://127.0.0.1:8791/health | python -m json.tool
curl -sS -o /tmp/speak.json -w "%{http_code}\n" \
  -H 'content-type: application/json' \
  -d '{"text":"hello","mood":"warm"}' \
  http://127.0.0.1:8791/v1/live/speak
cat /tmp/speak.json
```

Pass: health JSON contains `"backend": "rocm"` and `"amd_verified": false` and `"lip_sync": false`. Before Kokoro is installed the speak request prints `501`. After section 6's packages are installed, the same request can print `200` with `"lip_sync": false`. `"hip_build_detected": true` means this Python found a HIP build of PyTorch.

Containers were not run on strix1 on 2026-12-13: the user `ian` cannot open the docker socket, and podman is the runtime that works. This image has still not been started on AMD.

```bash
# group ids from `getent group video` and `getent group render`
# strix1 on 2026-12-13: video 983, render 987
export VIDEO_GID=$(getent group video | cut -d: -f3)
export RENDER_GID=$(getent group render | cut -d: -f3)
bin/up-engine.sh rocm
# equivalent when docker is denied:
# podman compose -f deploy/docker-compose.yml --profile rocm up --build
curl -sS http://127.0.0.1:8791/health
```

The image tag in `deploy/Dockerfile.rocm` is the gfx1151 tag from AMD's PyTorch page on 2026-12-13. If the pull fails, the tag moved; substitute the tag that the pull actually finds and record it. Do not set `HSA_OVERRIDE_GFX_VERSION` for that image.

CPU profile, no GPU, for the conversation loop against synthetic media:

```bash
bin/up-engine.sh cpu
curl -sS http://127.0.0.1:8791/health
```

## 4. Mind

Point the engine's turn route at the local server. Replace the URL and model with the ones already in use. No API key is sent when `--api-key` is omitted; the curl below sends one only if you export `MIND_KEY`.

```bash
# server already running, for example llama.cpp on :8080
curl -sS http://127.0.0.1:8791/v1/mind/turn \
  -H 'content-type: application/json' \
  -d "{\"text\":\"Say hello in five words.\",\"base_url\":\"http://127.0.0.1:8080/v1\",\"model\":\"YOUR_MODEL\",\"api_key\":\"${MIND_KEY:-}\"}"
```

HTTP status on `/v1/mind/turn`:

- **502** when the mind URL is unreachable or returns an error. The voice model is not called. On strix1 (2026-12-13) a dummy URL against the rocm backend returned 502 (`Connection refused`). The older text in this file that said this route returns 501 was wrong.
- **501** when the mind returns text and the voice backend cannot load (no HIP GPU, or Kokoro is not installed).
- **200** when the mind returns text and Kokoro queues audio. `lip_sync` stays false.

The strix1 mind that did answer was `halogen-qwen4-35b-a3b` at `http://127.0.0.1:18102/v1`, through the **mock** backend on port 8792: reply "Hello, I'm glad you're here." in 1.5 s, then a SAL1 chunk and `dropped_chunks` 1. That did not exercise Kokoro.

To test the mind wire without a voice model, start a second process on another port with the mock backend and send the turn there:

```bash
python -m halolive.engine.server --backend mock --host 127.0.0.1 --port 8792
curl -sS http://127.0.0.1:8792/v1/mind/turn \
  -H 'content-type: application/json' \
  -d '{"text":"Say hello in five words.","base_url":"http://127.0.0.1:8080/v1","model":"YOUR_MODEL"}'
```

Pass: `"reply"` contains the model's text, `"lip_sync": false`, `"amd_verified": false`. Then:

```bash
curl -sS -D - -o /tmp/chunk.sal1 \
  "http://127.0.0.1:8792/v1/live/next_chunk"
python - <<'PY'
blob = open("/tmp/chunk.sal1","rb").read()
print(blob[:4], len(blob))
assert blob[:4] == b"SAL1"
PY
```

Pass: the four bytes are `SAL1`. The picture is a solid color. It is not a face.

Barge-in:

```bash
curl -sS -H 'content-type: application/json' -d '{"text":"one","mood":"warm"}' http://127.0.0.1:8792/v1/live/speak
curl -sS -H 'content-type: application/json' -d '{}' http://127.0.0.1:8792/v1/live/barge_in
```

Pass: `"dropped_chunks"` is at least 1.

The vendored SparkLive bridge speaks the same chat protocol. A later milestone points `third_party/sparklive/gateway/webrtc_gateway.py --glitter-url http://127.0.0.1:8791` at this engine. That wiring is not part of sections 1–4.

## 5. Parakeet

Checkpoint: `nvidia/parakeet-tdt-0.6b-v3`. Package: `nemo_toolkit[asr]==3.0.0`. Device: `cuda:0` on the HIP build, fp32. CUDA graphs are forced off. Stock `from_pretrained` on NeMo 3.0.0 calls `cuDriverGetVersion` and raises `cuda.bindings` `DynamicLibNotFoundError` ("NVIDIA display driver"). That exception is not in the `except (ImportError, ModuleNotFoundError, EnvironmentError)` around the probe, so the load dies. `halolive.engine.hip_nemo` turns that exception into `ImportError` before the decoder imports the probe, then calls `change_decoding_strategy` with `use_cuda_graph_decoder` false.

Measured on strix1, 2026-12-13, by an independent script at commit `9759d990daa21069751957b714d6ffef4e5e0f6d`, not by this module: warm 0.091–0.095 s for 4.675 s of audio, cold 3.17–3.44 s, peak 4.71 GB, transcript exactly `Hello Ian, this is a test of the Halo Live voice on the Strix Halo.` `HSA_OVERRIDE_GFX_VERSION` was empty. ROCm 10.2.0, torch 2.15.0+rocm10.2.0, HIP 7.17.26434.

This repository's route still has to be run:

```bash
# engine already up: python -m halolive.engine.server --backend rocm --port 8791
curl -sS -D - -o /tmp/stt.json \
  -H 'content-type: audio/wav' \
  --data-binary @/tmp/kokoro-line.wav \
  http://127.0.0.1:8791/v1/audio/transcriptions
python -m json.tool /tmp/stt.json
```

Pass: HTTP 200, `"model": "nvidia/parakeet-tdt-0.6b-v3"`, `"cuda_graphs": false`, `"amd_verified": false`, and a transcript. Record `seconds`. Fail the section if the traceback imports TensorRT or opens a `.plan` file. A pass of the independent script does not by itself pass this route.

## 6. Voice

Default: `hexgrad/Kokoro-82M`, package `kokoro==0.9.4`, voice `af_heart`, `KPipeline(lang_code='a', device='cuda')`, 24 kHz, resampled to 44.1 kHz in the SAL1 chunk. License Apache-2.0. Mood is stored on the request and does not pick a different Kokoro voice. The picture in the chunk is a flat color.

Fish Speech S2-Pro and Drama 3 are optional. Leave `HALOLIVE_VOICE` unset or set it to `kokoro`. Setting `fish` or `drama3` returns 501 with an explanation. S2-Pro was not run on strix1 (its published path is a Docker image; that user has podman and did not run it). Drama 3 remains the model Fish documents as NVIDIA-only.

Measured on strix1, 2026-12-13, independent script, same commit and stack as section 5: load 22.2 s including download, cold time-to-first-audio 6.50 s, warm 0.473 s and 0.380 s for 4.67 s of audio (realtime factor about 0.10 and 0.08), peak 0.67 GB. The audio was not listened to; Parakeet's transcript of it matched the sentence above. `misaki` fetched `en_core_web_sm-3.8.0` on first run. espeak-ng is the G2P fallback; install it if Kokoro warns that it is missing (`pacman -S espeak-ng` on that Arch box).

Run this repository's path:

```bash
unset HALOLIVE_VOICE
python -m halolive.engine.server --backend rocm --host 127.0.0.1 --port 8791
# other shell
curl -sS -D - -o /tmp/speak.json \
  -H 'content-type: application/json' \
  -d '{"text":"Hello Ian, this is a test of the Halo Live voice on the Strix Halo.","mood":"warm"}' \
  http://127.0.0.1:8791/v1/live/speak
python -m json.tool /tmp/speak.json
curl -sS -D - -o /tmp/chunk.sal1 http://127.0.0.1:8791/v1/live/next_chunk
python - <<'PY'
blob = open("/tmp/chunk.sal1","rb").read()
assert blob[:4] == b"SAL1"
print("bytes", len(blob))
PY
```

Pass: speak is HTTP 200, `"voice": "hexgrad/Kokoro-82M"`, `"lip_sync": false`, `"amd_verified": false`, and the chunk starts with `SAL1`. Record time to first audio. This module has not been timed on AMD yet; the numbers in the paragraph above are the independent script only.

## 7. FlashHead

Still unmeasured. The named checkpoint is the Pro variant, which keeps the stack on Apache-2.0 weights:

| File | Repo | Size on the Hugging Face file page, 2026-12-13 |
|---|---|---|
| `Model_Pro/diffusion_pytorch_model.safetensors` | `Soul-AILab/SoulX-FlashHead-1_3B` | 6.03 GB |
| `VAE_Wan/Wan2.1_VAE.pth` | same | 508 MB |
| `model.safetensors` | `facebook/wav2vec2-base-960h` (Apache-2.0, 94,395,552 fp32 parameters) | about 360 MB |

Named files are about 6.9 GB. Do not download the whole FlashHead repository (about 19 GB): it also contains the Lite DiT and `VAE_LTX` (1.68 GB), and the model card says that LTX-Video 0.9 VAE is OpenRAIL-M.

```bash
git clone --depth 1 https://github.com/Soul-AILab/SoulX-FlashHead.git "$HOME/SoulX-FlashHead"
export HALOLIVE_FLASHHEAD_SRC="$HOME/SoulX-FlashHead"
export HALOLIVE_FLASHHEAD_WEIGHTS="$HOME/halolive/weights/flashhead"
export FLASHHEAD_LOSSY_ACCEL=0
# do not pip install flash_attn
python -m halolive.video.bench_flashhead \
  --frames 24 \
  --download \
  --image "$HOME/SoulX-FlashHead/examples/girl.png" \
  --audio /tmp/kokoro-line.wav
```

The script loads the Pro DiT as bf16, then, if the upstream package imports, times one chunk. `diffusion_s` is the generate wall time minus time spent inside `vae.decode`. `decode_s` is null when that method is never called. `gate_960ms_for_24_frames` scales the wall time to 24 frames when the pipeline returns a different count (upstream Pro comments describe a 28-frame new slice). `amd_verified` and `lip_sync` stay false. A missing number is not a pass.

Environment carried over from other video models on this APU, not a known FlashHead recipe:

```bash
export ROCBLAS_USE_HIPBLASLT=1
export HSA_ENABLE_SDMA=0
export HSA_USE_SVM=0
export TORCH_ROCM_AOTRITON_ENABLE_CACHE=1
# leave HSA_OVERRIDE_GFX_VERSION unset
```

If the chunk is slower than 960 ms, write the number down. Do not describe it as realtime.

## Install notes from strix1, 2026-12-13

`HALOLIVE_INSTALL_ROCM_TORCH=1 bin/install-strix.sh` with `PYTHON=~/.local/bin/python3.12` (system Python is 3.14). The 2.15.0+rocm10.2.0 pin worked. The torch wheel and `rocm-sdk-core` failed twice with `SSLError: [SSL] record layer failure` and succeeded on a later attempt. The script now retries pip (`--retries 8 --timeout 120`, and a loop around SSL failures). NumPy was absent after torch alone (`Failed to initialize NumPy`); the rocm extra installs it. `rocminfo` was at `/opt/rocm/bin/rocminfo`. GPU visible memory was 116.44 GiB. A 10× bf16 2048×2048 matmul took 0.112 s. CPU pytest on the box was 16 passed.

## 8. Explicit non-results

These do not count as a pass on this machine:

- `pytest` on the CPU VM, or `pytest` on the Strix box against the mock backend.
- A HIP compile of Glitter, a MOAT wave32 checkmark from an RX 7000 or RX 9000, or HIPIFY output.
- `torch.cuda.is_available()` by itself.
- LongCat or LTX finishing a clip. The live gate is the 960 ms chunk.

## Notes template

```
date:
box:
kernel:
rocm / amdgpu:
torch:
hip:
HSA_OVERRIDE_GFX_VERSION: (empty)
section:
command:
result:
wall time:
amd_verified: false
```
