#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start the engine container with docker or podman.
# strix1's user can use podman and cannot use the docker socket.
#
#   bin/up-engine.sh cpu
#   VIDEO_GID=$(getent group video | cut -d: -f3) \
#   RENDER_GID=$(getent group render | cut -d: -f3) \
#   bin/up-engine.sh rocm
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${1:-cpu}"
if [[ "$PROFILE" != "cpu" && "$PROFILE" != "rocm" ]]; then
  echo "usage: $0 cpu|rocm" >&2
  exit 2
fi

if docker info >/dev/null 2>&1; then
  RUNTIME=(docker)
elif command -v podman >/dev/null 2>&1; then
  RUNTIME=(podman)
else
  echo "Neither docker nor podman can run containers here." >&2
  exit 1
fi

echo "Using ${RUNTIME[*]} compose profile ${PROFILE}"
exec "${RUNTIME[@]}" compose -f "$ROOT/deploy/docker-compose.yml" --profile "$PROFILE" up --build
