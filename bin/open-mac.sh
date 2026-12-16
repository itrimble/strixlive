#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Open StrixLive UI on this Mac via SSH tunnel to strix1 (secure localhost origin for mic access).
# Usage:
#   bin/open-mac.sh            # attach to already-running strix1 :8790/:8791 and open browser
#   bin/open-mac.sh --start    # also start ~/halolive-0.2/bin/run-strix.sh on strix1 if not running
set -euo pipefail

STRIX_HOST="${STRIX_HOST:-strix1}"
REMOTE_DIR="${REMOTE_DIR:-~/halolive-0.2}"
REMOTE_GW_PORT="${REMOTE_GW_PORT:-8790}"
REMOTE_ENG_PORT="${REMOTE_ENG_PORT:-8791}"
START_REMOTE=0

for arg in "$@"; do
  case "$arg" in
    --start) START_REMOTE=1 ;;
    -h|--help)
      echo "usage: $0 [--start]"
      echo "  STRIX_HOST=strix1 REMOTE_GW_PORT=8790 REMOTE_ENG_PORT=8791 $0 [--start]"
      exit 0
      ;;
    *)
      echo "unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

pick_free_port() {
  local p="$1"
  while lsof -iTCP:"$p" -sTCP:LISTEN >/dev/null 2>&1; do
    p=$((p + 1))
  done
  echo "$p"
}

LOCAL_GW_PORT="${LOCAL_GW_PORT:-$(pick_free_port 8790)}"
LOCAL_ENG_PORT="${LOCAL_ENG_PORT:-$(pick_free_port 8791)}"
if [[ "$LOCAL_ENG_PORT" == "$LOCAL_GW_PORT" ]]; then
  LOCAL_ENG_PORT="$(pick_free_port $((LOCAL_GW_PORT + 1)))"
fi

REMOTE_PID=""
TUNNEL_PID=""

cleanup() {
  local code=$?
  trap - INT TERM EXIT
  if [[ -n "$TUNNEL_PID" ]] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
    kill "$TUNNEL_PID" 2>/dev/null || true
  fi
  if [[ -n "$REMOTE_PID" ]]; then
    ssh -o ConnectTimeout=5 "$STRIX_HOST" "kill $REMOTE_PID 2>/dev/null || true" >/dev/null 2>&1 || true
  fi
  wait 2>/dev/null || true
  exit "$code"
}
trap cleanup INT TERM EXIT

remote_healthy() {
  ssh -o ConnectTimeout=5 "$STRIX_HOST" \
    "curl -fsS --max-time 2 http://127.0.0.1:${REMOTE_GW_PORT}/health >/dev/null 2>&1 && curl -fsS --max-time 2 http://127.0.0.1:${REMOTE_ENG_PORT}/health >/dev/null 2>&1"
}

if ! remote_healthy; then
  if [[ "$START_REMOTE" -eq 1 ]]; then
    echo "[open-mac] Starting StrixLive on ${STRIX_HOST}..."
    REMOTE_PID="$(
      ssh -o ConnectTimeout=5 "$STRIX_HOST" \
        "mkdir -p ~/.cache/halolive-tmp && nohup bash -lc 'cd ${REMOTE_DIR} && exec ./bin/run-strix.sh' > ~/.cache/halolive-tmp/run-strix.log 2>&1 </dev/null & echo \$!"
    )"
    for _ in $(seq 1 360); do
      if remote_healthy; then
        break
      fi
      sleep 0.5
    done
  else
    echo "[open-mac] ${STRIX_HOST}:${REMOTE_GW_PORT}/${REMOTE_ENG_PORT} is not running yet." >&2
    echo "[open-mac] Either run './bin/run-strix.sh' on ${STRIX_HOST} or re-run '$0 --start'." >&2
    exit 1
  fi
fi

if ! remote_healthy; then
  echo "[open-mac] Remote services on ${STRIX_HOST} did not become healthy." >&2
  exit 1
fi

echo "[open-mac] Tunneling ${STRIX_HOST}:${REMOTE_GW_PORT} -> http://localhost:${LOCAL_GW_PORT}/ (engine -> :${LOCAL_ENG_PORT})"
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L "${LOCAL_GW_PORT}:127.0.0.1:${REMOTE_GW_PORT}" \
  -L "${LOCAL_ENG_PORT}:127.0.0.1:${REMOTE_ENG_PORT}" \
  "$STRIX_HOST" &
TUNNEL_PID=$!

for _ in $(seq 1 30); do
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
    echo "[open-mac] SSH tunnel failed." >&2
    exit 1
  fi
  if curl -fsS --max-time 2 "http://127.0.0.1:${LOCAL_GW_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

if command -v open >/dev/null 2>&1; then
  open "http://localhost:${LOCAL_GW_PORT}/"
fi
echo "[open-mac] Ready at http://localhost:${LOCAL_GW_PORT}/ — press Ctrl-C to close tunnel."
wait "$TUNNEL_PID"
