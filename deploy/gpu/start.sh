#!/usr/bin/env bash
# The GPU box (EXPERIMENTS.md, D2): the fine-tuned chat model (vLLM 0.34.0, Qwen/Qwen3-4B-Instruct-2507 bf16 + the
# LoRA adapter from Hugging Face) and the PP-OCRv6 service, both on 127.0.0.1 only, reachable from the app box through
# a reverse ssh tunnel this box opens. For a fresh Ubuntu CUDA container without systemd (a rented pod) or any Linux
# box with an NVIDIA GPU (driver 580 or newer: torch is built for CUDA 13.0). Run it from a checkout of this
# repository:
#
#   bash deploy/gpu/start.sh       # settings: environment, else deploy/gpu/gpu.env (GPU_ENV); list in deploy/README.md
#   bash deploy/gpu/stop.sh        # stops it and the three processes
#
# Idempotent: installs and downloads go to STATE_DIR and are checked, not redone, on the next run; a second copy while
# one runs exits at once. Then it stays in the foreground and keeps vLLM, the OCR service and the tunnel alive
# (restart with back-off 2 s doubling to 60 s; one log file each in STATE_DIR/logs, cut at 50 MB). It exits non-zero
# only when the GPU itself is unusable (nvidia-smi fails 3 times in a row, 30 s apart).
set -euo pipefail
. "$(dirname "$0")/env.sh"
say() { echo "$(date '+%F %T') $*"; }
# One line, "start.sh exited unexpectedly: exit code N", when a command fails under set -e (with its line from the ERR
# trap; bash gives none for a command inside a function; for a code above 128, the signal that ended that command) or
# when the script exits after its own message. A run ended by a signal that has no trap prints nothing: HUP (a closed
# ssh session, when not started with nohup) because bash hands the EXIT trap the status of the last finished command,
# not the signal; kill -9 because no trap runs at all. A stop is silent: after the INT/TERM trap below it exits 0;
# before that line only because every top-level command there leaves status 0, a property of the current lines (a
# top-level `[[ ... ]] && x` there would make a stop print a wrong line). 130 and 143 print nothing either: a command
# ended by INT/TERM, as stop.sh signals the running command too. Each EXIT trap calls exit_note last, after its
# clean-up, and a failed write of the line does not stop the exit.
fail_line=
trap 'fail_line=$LINENO' ERR
exit_note() {
  local rc=$1 sig= at=
  (( rc == 0 || rc == 130 || rc == 143 )) && return 0
  (( rc > 128 )) && sig=$(kill -l $((rc - 128)) 2>/dev/null || true)
  [[ -n $fail_line ]] && at=", failing command at line $fail_line"
  say "start.sh exited unexpectedly: exit code $rc${sig:+ (signal $sig)}$at" || true
}
trap 'exit_note $?' EXIT
BASE_MODEL=${BASE_MODEL:-Qwen/Qwen3-4B-Instruct-2507}
# The base model's commit: by default the full form of the revision EXPERIMENTS.md, E12 names for this model
# (cdbee75f17); set it empty for the repo's latest. Another BASE_MODEL gets no default revision.
if [[ $BASE_MODEL == Qwen/Qwen3-4B-Instruct-2507 ]]; then
  BASE_REVISION=${BASE_REVISION-cdbee75f17c01a7cc42f958dc650907174af0554}
else
  BASE_REVISION=${BASE_REVISION:-}
fi
SERVED_NAME=${SERVED_NAME:-qwen3-4b-e13c}  # the app's CHAT_MODELS entry is local:$SERVED_NAME
VLLM_VERSION=${VLLM_VERSION:-0.34.0}
GPU_UTIL=${GPU_UTIL:-0.70}                 # leaves about 7 GB of 24 GB (4.8 GB of 16 GB) for OCR
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
VLLM_PORT=${VLLM_PORT:-8000}
OCR_PORT=${OCR_PORT:-8100}
OCR=${OCR:-on}
TUNNEL_PORT=${TUNNEL_PORT:-2222}
TUNNEL_USER=${TUNNEL_USER:-tunnel}
TUNNEL_KEY=${TUNNEL_KEY:-$STATE_DIR/tunnel_key}
MIN_DRIVER=580
LOG_MAX=$((50 * 1024 * 1024))
for v in ADAPTER_REPO ADAPTER_SHA256 HF_TOKEN TUNNEL_HOST; do
  [[ -n ${!v:-} ]] || { echo "set $v (deploy/README.md, GPU box settings)" >&2; exit 2; }
done
[[ -r $TUNNEL_KEY ]] || { echo "no tunnel key at $TUNNEL_KEY (TUNNEL_KEY)" >&2; exit 2; }
[[ $OCR == on || $OCR == off ]] || { echo "OCR=on|off" >&2; exit 2; }

mkdir -p "$STATE_DIR"/{logs,run,bin}
LOGS=$STATE_DIR/logs RUN=$STATE_DIR/run
exec 9>"$RUN/start.lock"
flock -n 9 || { echo "already running (pid $(cat "$RUN/start.pid" 2>/dev/null)); logs in $LOGS"; exit 0; }
echo $$ >"$RUN/start.pid"
export HF_HOME=${HF_HOME:-$STATE_DIR/hf} PADDLE_PDX_CACHE_HOME=${PADDLE_PDX_CACHE_HOME:-$STATE_DIR/paddlex} \
  UV_CACHE_DIR=$STATE_DIR/uv-cache UV_PYTHON_INSTALL_DIR=$STATE_DIR/python PATH=$STATE_DIR/bin:$PATH \
  UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300} HF_HUB_DISABLE_PROGRESS_BARS=1 \
  VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  VLLM_HTTP_TIMEOUT_KEEP_ALIVE=30
# VLLM_HTTP_TIMEOUT_KEEP_ALIVE: vLLM closes an idle connection after 5 s by default, the app's client drops one after
# 5 s too; through the tunnel the client then reuses a connection the server has just closed ("Server disconnected",
# a fallback and 60 s without the local model). The server must keep it longer than the client.
export BASE_MODEL BASE_REVISION ADAPTER_REPO ADAPTER_REVISION=${ADAPTER_REVISION:-} HF_TOKEN

# ---------------------------------------------------------------- the GPU
gpu_ok() { nvidia-smi -L >/dev/null 2>&1; }
gpu_ok || { say "GPU unusable: nvidia-smi fails"; exit 3; }
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader
driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
(( ${driver%%.*} >= MIN_DRIVER )) || { say "driver $driver: torch for CUDA 13.0 needs $MIN_DRIVER or newer"; exit 3; }
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
  say "note: other processes hold GPU memory (vLLM takes GPU_UTIL=$GPU_UTIL of the card and stops if it is not free)"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
fi

# ---------------------------------------------------------------- tools, then the two environments
# gcc: Triton compiles a small C stub against the venv's Python headers when vLLM starts.
if ! command -v ssh >/dev/null || ! command -v curl >/dev/null || ! command -v gcc >/dev/null; then
  [[ $(id -u) == 0 ]] || { say "need ssh, curl and gcc (apt-get install openssh-client curl gcc libc6-dev as root)"; exit 2; }
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-client curl ca-certificates gcc \
    libc6-dev >/dev/null
fi
if ! command -v uv >/dev/null; then
  say "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$STATE_DIR/bin" UV_NO_MODIFY_PATH=1 sh >/dev/null
fi

# ---------------------------------------------------------------- the tunnel key: a private copy in the box's memory
# ssh refuses a private key that other users can read, and some volumes ignore chmod: on a rented pod (EXPERIMENTS.md,
# D2) /workspace, which holds STATE_DIR and the checkout, is a network mount where every file stays mode 666. So ssh
# always runs from a copy written with mode 600 into a mode-700 directory under /dev/shm: a tmpfs in the box's own
# memory (in a container too), where chmod holds, and the copy never reaches a disk. Each start overwrites the copy;
# stopping removes it, and so does a reboot.
KEY_DIR=/dev/shm/pretransfer-gpu-$(id -u)
KEY_COPY=$KEY_DIR/tunnel_key
mkdir -p -m 700 "$KEY_DIR" 2>/dev/null && [[ -O $KEY_DIR && ! -L $KEY_DIR ]] && chmod 700 "$KEY_DIR" \
  || { say "cannot keep the tunnel key copy in $KEY_DIR (needs /dev/shm and a directory of this user)"; exit 2; }
trap 'rc=$?; rm -f "$KEY_COPY"; exit_note "$rc"' EXIT  # until stop_all takes over below (it removes the copy too)
(umask 077 && install -m 600 "$TUNNEL_KEY" "$KEY_COPY")
err=$(ssh-keygen -y -P "" -f "$KEY_COPY" 2>&1 >/dev/null </dev/null) \
  && [[ $(stat -c %u:%a "$KEY_COPY") == "$(id -u):600" ]] \
  || { err=$(printf %s "$err" | tr -s '\r\n' ' ')
    say "the tunnel key copy $KEY_COPY is not usable by ssh${err:+ (${err% })}; TUNNEL_KEY must be a private key" \
      "without a passphrase"; exit 2; }

# Both venvs on uv's own Python 3.12 build: it ships the headers Triton compiles against (a system Python often has
# none without python3-dev). A marker that does not match means a fresh venv.
VENV=$STATE_DIR/venv-vllm VPY=$STATE_DIR/venv-vllm/bin/python
want="vllm==$VLLM_VERSION managed-python-3.12"
if [[ "$(cat "$VENV/.installed" 2>/dev/null)" != "$want" ]]; then
  say "installing vllm==$VLLM_VERSION into $VENV"
  rm -rf "$VENV"
  uv venv -q --python-preference only-managed -p 3.12 "$VENV"
  uv pip install -q -p "$VPY" "vllm==$VLLM_VERSION"
  echo "$want" >"$VENV/.installed"
fi
OVENV=$STATE_DIR/venv-ocr OPY=$STATE_DIR/venv-ocr/bin/python
if [[ $OCR == on ]]; then
  want="$(sha256sum "$REPO/requirements-ocr.txt" | cut -d' ' -f1) managed-python-3.12"
  if [[ "$(cat "$OVENV/.installed" 2>/dev/null)" != "$want" ]]; then
    say "installing the OCR packages (requirements-ocr.txt) into $OVENV"
    rm -rf "$OVENV"
    uv venv -q --python-preference only-managed -p 3.12 "$OVENV"
    echo "PyYAML==6.0.3" >"$STATE_DIR/ocr-override.txt"  # see requirements-ocr.txt
    uv pip install -q -p "$OPY" -r "$REPO/requirements-ocr.txt" --override "$STATE_DIR/ocr-override.txt" \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
    echo "$want" >"$OVENV/.installed"
  fi
  [[ -f $STATE_DIR/warmup.png ]] || "$OPY" -c "
from PIL import Image, ImageDraw
im = Image.new('RGB', (640, 160), 'white')
ImageDraw.Draw(im).text((20, 60), 'STK 0123 4567 890  Vietcombank', fill='black')
im.save('$STATE_DIR/warmup.png')"
fi

# ---------------------------------------------------------------- weights: the base model and the adapter (checked)
say "base model $BASE_MODEL${BASE_REVISION:+@$BASE_REVISION} and adapter" \
  "$ADAPTER_REPO${ADAPTER_REVISION:+@$ADAPTER_REVISION} (cache $HF_HOME)"
BASE_PATH=$("$VPY" -c "
import os
from huggingface_hub import snapshot_download
print(snapshot_download(os.environ['BASE_MODEL'], revision=os.environ.get('BASE_REVISION') or None, token=False,
                        allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja', 'tokenizer*']))")
ADAPTER_PATH=$("$VPY" -c "
import os
from huggingface_hub import snapshot_download
print(snapshot_download(os.environ['ADAPTER_REPO'], revision=os.environ.get('ADAPTER_REVISION') or None,
                        allow_patterns=['adapter_config.json', 'adapter_model.safetensors']))")
got=$(sha256sum "$ADAPTER_PATH/adapter_model.safetensors" | cut -d' ' -f1)
[[ $got == "$ADAPTER_SHA256" ]] || { say "adapter_model.safetensors sha256 $got, expected ADAPTER_SHA256"; exit 2; }
RANK=$("$VPY" -c "import json, sys; print(json.load(open(sys.argv[1]))['r'])" "$ADAPTER_PATH/adapter_config.json")
say "adapter checked: sha256 ok, rank $RANK"

# ---------------------------------------------------------------- keep three processes alive
rotate() { [[ -f $1 ]] && (( $(stat -c %s "$1") > LOG_MAX )) && { cp "$1" "$1.1"; : >"$1"; }; return 0; }
keep() {  # name, command...: run it in its own process group; when it exits, clean the group and start it again
  local name=$1 delay=2 log=$LOGS/$1.log rc t0 pid
  shift
  while true; do
    rotate "$log"
    echo "$(date '+%F %T') start $name" >>"$log"
    t0=$SECONDS
    setsid "$@" >>"$log" 2>&1 &
    pid=$!
    echo "$pid" >"$RUN/$name.pid"
    wait "$pid" && rc=0 || rc=$?
    kill -- -"$pid" 2>/dev/null || true  # children the process left behind (vLLM's engine core)
    echo "$(date '+%F %T') $name exited ($rc); again in $delay s" >>"$log"
    (( SECONDS - t0 >= 300 )) && delay=2
    sleep "$delay"
    delay=$(( delay * 2 > 60 ? 60 : delay * 2 ))
  done
}
stop_all() {
  local rc=$?
  trap - EXIT INT TERM
  say "stopping"
  for j in $(jobs -p); do kill "$j" 2>/dev/null || true; done
  for n in tunnel ocr vllm; do
    [[ -f $RUN/$n.pid ]] && kill -- -"$(cat "$RUN/$n.pid")" 2>/dev/null || true
  done
  for _ in $(seq 30); do
    alive=0
    for n in tunnel ocr vllm; do [[ -f $RUN/$n.pid ]] && kill -0 -- -"$(cat "$RUN/$n.pid")" 2>/dev/null && alive=1; done
    (( alive )) || break
    sleep 1
  done
  for n in tunnel ocr vllm; do
    [[ -f $RUN/$n.pid ]] && kill -9 -- -"$(cat "$RUN/$n.pid")" 2>/dev/null || true
    rm -f "$RUN/$n.pid"
  done
  rm -f "$RUN/start.pid" "$KEY_COPY"
  exit_note "$rc"
}
trap stop_all EXIT
trap 'exit 0' INT TERM

forwards=(-R "0.0.0.0:8000:127.0.0.1:$VLLM_PORT")
[[ $OCR == on ]] && forwards+=(-R "0.0.0.0:8100:127.0.0.1:$OCR_PORT")
hostcheck=(-o StrictHostKeyChecking=accept-new)
if [[ -n ${TUNNEL_HOSTKEY:-} ]]; then  # pin the app box's host key (printed by its tunnel container at start)
  hk=$TUNNEL_HOST; [[ $TUNNEL_PORT == 22 ]] || hk="[$TUNNEL_HOST]:$TUNNEL_PORT"
  echo "$hk $TUNNEL_HOSTKEY" >"$STATE_DIR/known_hosts"
  hostcheck=(-o StrictHostKeyChecking=yes)
fi
keep tunnel ssh -N -T -i "$KEY_COPY" -p "$TUNNEL_PORT" -o BatchMode=yes -o IdentitiesOnly=yes \
  -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ConnectTimeout=15 \
  -o UserKnownHostsFile="$STATE_DIR/known_hosts" "${hostcheck[@]}" "${forwards[@]}" "$TUNNEL_USER@$TUNNEL_HOST" &

keep vllm "$VPY" -m vllm.entrypoints.openai.api_server --model "$BASE_PATH" \
  --served-model-name qwen3-4b-instruct-2507 --host 127.0.0.1 --port "$VLLM_PORT" --dtype bfloat16 \
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs "$MAX_NUM_SEQS" \
  --enable-lora --max-lora-rank "$RANK" --max-loras 1 --lora-modules "$SERVED_NAME=$ADAPTER_PATH" &

up() { curl -fsS -m 3 "$1" >/dev/null 2>&1; }
say "starting vLLM (log $LOGS/vllm.log)"
n=0
until up "http://127.0.0.1:$VLLM_PORT/v1/models"; do  # OCR starts after vLLM has measured its memory
  gpu_ok || { say "GPU unusable"; exit 3; }
  sleep 5; n=$((n + 1)); (( n % 12 )) || say "still waiting for vLLM: $(tail -n 1 "$LOGS/vllm.log" | cut -c1-200)"
done
say "vLLM ready: $SERVED_NAME on 127.0.0.1:$VLLM_PORT"
if [[ $OCR == on ]]; then
  (cd "$REPO" && keep ocr "$OPY" -m e1.ocr_service --port "$OCR_PORT" --warmup "$STATE_DIR/warmup.png") &
  say "starting OCR (log $LOGS/ocr.log)"
  n=0
  until up "http://127.0.0.1:$OCR_PORT/health"; do
    sleep 5; n=$((n + 1)); (( n % 12 )) || say "still waiting for OCR: $(tail -n 1 "$LOGS/ocr.log" | cut -c1-200)"
  done
  say "OCR ready on 127.0.0.1:$OCR_PORT"
fi

say "running; tunnel to $TUNNEL_HOST:$TUNNEL_PORT (log $LOGS/tunnel.log). Stop: bash deploy/gpu/stop.sh"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

# Warm-up, right after `running`: one chat completion and one phone screenshot, so the first visitor does not pay for
# first-request work. The OCR service's own --warmup read (a small generated image) is not enough: in the deployment
# rehearsal (EXPERIMENTS.md, D2) the first real screenshot after it still missed the app's OCR cross-check deadline
# (core/ocr_check.py, GRACE) and the next one did not. A failed warm-up is only logged.
t0=$SECONDS
chat='{"model": "'"$SERVED_NAME"'", "messages": [{"role": "user", "content": "Xin chào"}], "max_tokens": 16,
  "temperature": 0, "chat_template_kwargs": {"enable_thinking": false}, "response_format": {"type": "json_schema",
  "json_schema": {"name": "out", "schema": {"type": "object", "properties": {"cau_hoi": {"type": "string"}}}}}}'
if curl -fsS -m 60 -o /dev/null -H 'Content-Type: application/json' -d "$chat" \
  "http://127.0.0.1:$VLLM_PORT/v1/chat/completions"; then
  say "warm-up: chat completion ok ($((SECONDS - t0)) s)"
else
  say "warm-up: chat completion failed (the service keeps running)"
fi
if [[ $OCR == on ]]; then
  img=$(ls "$REPO"/web/samples/*.png 2>/dev/null | head -n 1 || true)
  t0=$SECONDS
  # The request core/ocr_check.py sends: POST /ocr, the image bytes as the body, no Content-Type
  if [[ -n $img ]] && curl -fsS -m 60 -o /dev/null -H 'Content-Type:' --data-binary "@$img" \
    "http://127.0.0.1:$OCR_PORT/ocr"; then
    say "warm-up: OCR read $(basename "$img") ok ($((SECONDS - t0)) s)"
  else
    say "warm-up: OCR read failed or no web/samples/*.png (the service keeps running)"
  fi
fi

fails=0
while true; do
  sleep 30
  if gpu_ok; then fails=0; else fails=$((fails + 1)); say "nvidia-smi failed ($fails)"; fi
  (( fails < 3 )) || { say "GPU unusable: stopping"; exit 3; }
  for f in "$LOGS"/*.log; do rotate "$f"; done
done
