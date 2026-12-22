#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start FastFlowLM (flm) XDNA2 NPU sidecar on Strix Halo with the 2-context golden pair:
#   - qwen3.5:2b (text + vision: memory summaries, proactive briefings, camera vision)
#   - whisper-v3:turbo (0% iGPU speech-to-text)
set -euo pipefail

NPU_PORT="${HALOLIVE_NPU_PORT:-13307}"
NPU_LLM="${HALOLIVE_NPU_LLM_MODEL:-qwen3.5:2b}"
NPU_ASR="${HALOLIVE_NPU_ASR_MODEL:-whisper-v3:turbo}"
NPU_PMODE="${HALOLIVE_NPU_PMODE:-performance}"

XDNA_PLUGIN_DIR="${HALOLIVE_XDNA_PLUGIN_DIR:-$HOME/opt/xdna-plugin}"
if [[ -d "$XDNA_PLUGIN_DIR/lib" ]]; then
  export LD_LIBRARY_PATH="$XDNA_PLUGIN_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

FLM_BIN=""
if [[ -x "$XDNA_PLUGIN_DIR/bin/flm" ]]; then
  FLM_BIN="$XDNA_PLUGIN_DIR/bin/flm"
elif command -v flm >/dev/null 2>&1; then
  FLM_BIN="$(command -v flm)"
else
  echo "Missing 'flm' binary (checked $XDNA_PLUGIN_DIR/bin/flm and PATH)." >&2
  exit 1
fi

MEMLOCK_LIMIT="$(ulimit -l 2>/dev/null || echo unknown)"
if [[ "$MEMLOCK_LIMIT" != "unlimited" ]]; then
  echo "[npu-sidecar] Warning: ulimit -l is '$MEMLOCK_LIMIT' (expected 'unlimited' from /etc/security/limits.d/99-amdxdna-memlock.conf)." >&2
fi

echo "[npu-sidecar] Starting $FLM_BIN serve $NPU_LLM -a $NPU_ASR --pmode $NPU_PMODE --port $NPU_PORT"
exec "$FLM_BIN" serve "$NPU_LLM" -a "$NPU_ASR" --pmode "$NPU_PMODE" --port "$NPU_PORT"
