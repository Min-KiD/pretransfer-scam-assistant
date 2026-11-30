#!/usr/bin/env bash
# Stops deploy/gpu/start.sh and its three processes (vLLM, OCR, tunnel); waits until its lock is free.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
GPU_ENV=${GPU_ENV:-$REPO/deploy/gpu/gpu.env}
if [[ -f $GPU_ENV ]]; then set -a; . "$GPU_ENV"; set +a; fi
if [[ -z ${STATE_DIR:-} ]]; then
  if [[ -d /workspace && -w /workspace ]]; then STATE_DIR=/workspace/pretransfer-gpu; else STATE_DIR=$REPO/.cache/gpu; fi
fi
pid=$(cat "$STATE_DIR/run/start.pid" 2>/dev/null || true)
[[ -n $pid ]] && kill -0 "$pid" 2>/dev/null || { echo "not running"; exit 0; }
kill -TERM "$pid"
flock -w 60 "$STATE_DIR/run/start.lock" true && echo "stopped" || { echo "still running after 60 s (pid $pid)"; exit 1; }
