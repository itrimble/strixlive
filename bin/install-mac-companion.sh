#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install and start the StrixLive Mac Companion as a user LaunchAgent.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY_BIN="${PYTHON_BIN:-$(command -v python3)}"
TOK_FILE="${HOME}/.config/halolive/companion.token"
PLIST="${HOME}/Library/LaunchAgents/com.ian.strixlive-companion.plist"
PORT="${COMPANION_PORT:-8796}"
HOST_BIND="${COMPANION_HOST:-0.0.0.0}"
STRIX_URL="${STRIXLIVE_URL:-http://strix1:8790}"

mkdir -p "$(dirname "$TOK_FILE")" "$(dirname "$PLIST")"
if [[ ! -s "$TOK_FILE" ]]; then
  umask 077
  "$PY_BIN" -c 'import secrets; print(secrets.token_urlsafe(24))' > "$TOK_FILE"
  echo "[companion] Created token at $TOK_FILE"
else
  chmod 600 "$TOK_FILE"
  echo "[companion] Using existing token at $TOK_FILE"
fi

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.ian.strixlive-companion</string>
  <key>ProgramArguments</key>
  <array>
    <string>${PY_BIN}</string>
    <string>${REPO_ROOT}/bin/strixlive-companion.py</string>
    <string>--host</string>
    <string>${HOST_BIND}</string>
    <string>--port</string>
    <string>${PORT}</string>
    <string>--token-file</string>
    <string>${TOK_FILE}</string>
    <string>--strix-url</string>
    <string>${STRIX_URL}</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PYTHONPATH</key>
    <string>${REPO_ROOT}</string>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardOutPath</key>
  <string>/tmp/strixlive-companion.log</string>
  <key>StandardErrorPath</key>
  <string>/tmp/strixlive-companion.log</string>
</dict>
</plist>
EOF

UID_NUM="$(id -u)"
launchctl bootout "gui/${UID_NUM}/com.ian.strixlive-companion" >/dev/null 2>&1 || true
launchctl bootstrap "gui/${UID_NUM}" "$PLIST"

for _ in $(seq 1 15); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[companion] Listening cleanly on port ${PORT}:"
    curl -sf "http://127.0.0.1:${PORT}/health"
    echo ""
    exit 0
  fi
  sleep 0.4
done

echo "[companion] Timed out waiting for http://127.0.0.1:${PORT}/health" >&2
tail -n 30 /tmp/strixlive-companion.log >&2 || true
exit 1
