#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Expose StrixLive (:8790) over Tailnet-only HTTPS via Tailscale Serve and optionally ensure an access token.
set -euo pipefail

HTTPS_PORT="${1:-443}"
LOCAL_PORT="${2:-8790}"
WITH_TOKEN="${WITH_TOKEN:-0}"

if ! command -v tailscale >/dev/null 2>&1; then
  echo "tailscale CLI not found." >&2
  exit 1
fi

if [[ "$WITH_TOKEN" == "1" ]]; then
  TOK_FILE="$HOME/.config/halolive/access.token"
  if [[ ! -s "$TOK_FILE" ]]; then
    mkdir -p "$(dirname "$TOK_FILE")"
    umask 077
    python3 -c 'import secrets; print(secrets.token_urlsafe(24))' > "$TOK_FILE"
    echo "[strixlive] Created remote access token at $TOK_FILE"
  else
    echo "[strixlive] Existing access token preserved at $TOK_FILE"
  fi
fi

# Ensure an older serve rule on LOCAL_PORT does not collide with gateway binding 0.0.0.0:LOCAL_PORT.
if [[ "$HTTPS_PORT" != "$LOCAL_PORT" ]]; then
  tailscale serve --https="${LOCAL_PORT}" off >/dev/null 2>&1 || true
fi

echo "[strixlive] Enabling Tailnet-only HTTPS Serve for http://127.0.0.1:${LOCAL_PORT} on https port ${HTTPS_PORT}..."
tailscale serve --bg --https="${HTTPS_PORT}" "http://127.0.0.1:${LOCAL_PORT}"
tailscale serve status
