#!/usr/bin/env bash
# Development server on the training box (the GPU server): it serves the adapter from the local training output.
# The deployed path is deploy/gpu/start.sh, which serves the same model from its own venv and ADAPTER_REPO.
# The app's chat model: Qwen3-4B-Instruct-2507 (bf16) in vLLM with the E13 Run C LoRA adapter
# (epoch 2), served as "qwen3-4b-e13c". Same vLLM settings as part C of scripts/e13_run.sh (not in this archive)
# except the memory share.
# Measured under the app's condition (E17: account line "chưa rõ có khớp" for the name match, test set v2, 475 cases):
# right scenario 87.8% (417/475); scams called ordinary 3 of 225; ordinary called scam 4 of 250.
#
#   bash scripts/serve_chat.sh                                   # Run C epoch 2
#   ADAPTER=.cache/e13/lora/runB/epoch-1 NAME=qwen3-4b-e13b bash scripts/serve_chat.sh   # Run B (one epoch only)
#   GPU_UTIL=0.6 PORT=8001 bash scripts/serve_chat.sh
#
# Runs in the foreground until stopped (Ctrl-C). Never kills another job. Other processes on the GPU (the OCR service
# shares the card) are listed, and vLLM starts anyway with GPU_UTIL of the card's memory (default 0.70); vLLM itself
# stops at start if that much is not free.
# Then on the app's machine (through an ssh tunnel to this port if the app runs elsewhere):
#   LOCAL_LLM_URL=http://127.0.0.1:$PORT/v1 CHAT_MODEL=local:qwen3-4b-e13c ./run_app.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export HOME=$ROOT/.cache/home HF_HOME=$ROOT/.cache/hf XDG_CACHE_HOME=$ROOT/.cache/xdg TMPDIR=$ROOT/.cache/tmp \
  TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VPY=$ROOT/.venv-e4/bin/python
BASE=Qwen/Qwen3-4B-Instruct-2507
PORT=${PORT:-8000}
RANK=${RANK:-16}
ADAPTER=${ADAPTER:-$ROOT/.cache/e13/lora/runC/epoch-2}
NAME=${NAME:-qwen3-4b-e13c}
GPU_UTIL=${GPU_UTIL:-0.70}
[[ -f $ADAPTER/adapter_config.json ]] || { echo "no adapter at $ADAPTER"; exit 1; }
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; then
  echo "note: other processes hold GPU memory; starting with --gpu-memory-utilization $GPU_UTIL"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
fi
path=$("$VPY" -c "from e1.open_models import snapshot; print(snapshot('$BASE', download=False))")
echo "serving $BASE + $ADAPTER as $NAME on 127.0.0.1:$PORT"
echo "app: LOCAL_LLM_URL=http://127.0.0.1:$PORT/v1 CHAT_MODEL=local:$NAME"
exec "$VPY" -m vllm.entrypoints.openai.api_server --model "$path" --served-model-name qwen3-4b-instruct-2507 \
  --host 127.0.0.1 --port "$PORT" --max-model-len 16384 --gpu-memory-utilization "$GPU_UTIL" --max-num-seqs 8 \
  --enable-lora --max-lora-rank "$RANK" --max-loras 1 --lora-modules "$NAME=$ADAPTER"
