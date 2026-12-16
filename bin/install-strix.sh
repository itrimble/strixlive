#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Prepare a venv for Halo Live. Safe to run on a CPU machine: the ROCm torch
# wheel and the NeMo/Kokoro extra are installed only when
# HALOLIVE_INSTALL_ROCM_TORCH=1.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "python3 is required. On strix1 the system Python is 3.14; pass PYTHON=~/.local/bin/python3.12" >&2
  exit 1
fi

pip_retry() {
  local attempt=1
  local max=6
  local delay=5
  while true; do
    if python -m pip install --retries 8 --timeout 120 "$@"; then
      return 0
    fi
    if (( attempt >= max )); then
      echo "pip failed after ${max} attempts: $*" >&2
      return 1
    fi
    echo "pip failed (attempt ${attempt}/${max}, often an SSL reset). Sleeping ${delay}s." >&2
    sleep "${delay}"
    attempt=$((attempt + 1))
    delay=$((delay * 2))
  done
}

"$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip_retry -U pip
pip_retry -e ".[dev]"

echo
echo "Halo Live venv: $ROOT/.venv"
echo "CPU check:  pytest"
echo "Mock engine: python -m halolive.engine.server --backend mock --port 8791"
echo

ROCMINFO=""
if command -v rocminfo >/dev/null 2>&1; then
  ROCMINFO="$(command -v rocminfo)"
elif [[ -x /opt/rocm/bin/rocminfo ]]; then
  ROCMINFO=/opt/rocm/bin/rocminfo
fi
if [[ -n "$ROCMINFO" ]]; then
  echo "rocminfo ($ROCMINFO) gfx lines:"
  "$ROCMINFO" | grep -E 'gfx' || true
else
  echo "rocminfo is not on PATH and /opt/rocm/bin/rocminfo is absent."
  echo "That is expected on a machine without ROCm."
fi

if [[ "${HALOLIVE_INSTALL_ROCM_TORCH:-0}" == "1" ]]; then
  echo "Installing the gfx1151 torch wheel pinned from the 2026-12-13 install page."
  pip_retry --index-url https://stable.repo.amd.com/rocm/whl-next/ \
    "torch[device-gfx1151]==2.15.0+rocm10.2.0"
  echo "Installing numpy, NeMo 3.0.0, and Kokoro 0.9.4 without replacing that torch wheel."
  pip_retry "numpy>=2" "kokoro==0.9.4" "soundfile>=0.12" "safetensors>=0.4" "huggingface_hub>=0.26" \
    "nemo_toolkit[asr]==3.0.0"
  python - <<'PY'
import torch
print("torch", torch.__version__)
print("hip", getattr(torch.version, "hip", None))
print("cuda_is_available", torch.cuda.is_available())
print("numpy", __import__("numpy").__version__)
print("amd_verified", False)
if "rocm" not in torch.__version__:
    raise SystemExit("torch was replaced by a build that is not the ROCm wheel")
PY
else
  echo "Skipping the ROCm torch wheel and the NeMo/Kokoro extra."
  echo "On a Strix box: HALOLIVE_INSTALL_ROCM_TORCH=1 $0"
fi

echo
echo "HSA_OVERRIDE_GFX_VERSION is not set by this script. Leave it unset for native gfx1151."
echo "Container runtime: bin/up-engine.sh uses docker when it can talk to the daemon, otherwise podman."
echo "Next: STRIX_TEST.md"
