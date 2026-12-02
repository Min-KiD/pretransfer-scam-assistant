#!/usr/bin/env bash
# Stops deploy/gpu/start.sh and its three processes (vLLM, OCR, tunnel); waits until its lock is free.
set -euo pipefail
. "$(dirname "$0")/env.sh"
pid=$(cat "$STATE_DIR/run/start.pid" 2>/dev/null || true)
[[ -n $pid ]] && kill -0 "$pid" 2>/dev/null || { echo "not running"; exit 0; }
# Its direct children too, read before the script can exit: bash runs its TERM trap only once the foreground command
# ends (an install or download can take minutes), and before the downloads finish it has no TERM trap and dies at
# once, leaving that command behind. Read from /proc: minimal CUDA images have no pkill.
children=$(cat /proc/"$pid"/task/*/children 2>/dev/null || true)
kill -TERM "$pid"
[[ -z $children ]] || kill -TERM $children 2>/dev/null || true
flock -w 60 "$STATE_DIR/run/start.lock" true && echo "stopped" || { echo "still running after 60 s (pid $pid)"; exit 1; }
