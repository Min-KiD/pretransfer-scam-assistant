#!/usr/bin/env bash
# The app's chat model on the GPU server: Qwen3-4B-Instruct-2507 (bf16) in vLLM with the E13 LoRA adapter, served as
# "qwen3-4b-e13". Same vLLM settings as scripts/e13_run.sh part C, where the adapter was measured (86.5% on test set v2).
#
#   bash scripts/serve_chat.sh                              # Run B adapter, epoch with the lowest val loss
#   ADAPTER=.cache/e13/lora/runC/epoch-2 bash scripts/serve_chat.sh
#
# Runs in the foreground until stopped (Ctrl-C). Never kills another job: stops if the GPU is already in use.
# Then on the app's machine (through an ssh tunnel to this port if the app runs elsewhere):
#   LOCAL_LLM_URL=http://127.0.0.1:$PORT/v1 CHAT_MODEL=local:qwen3-4b-e13 ./run_app.sh
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export HOME=$ROOT/.cache/home HF_HOME=$ROOT/.cache/hf XDG_CACHE_HOME=$ROOT/.cache/xdg TMPDIR=$ROOT/.cache/tmp \
  TOKENIZERS_PARALLELISM=false VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VPY=$ROOT/.venv-e4/bin/python
BASE=Qwen/Qwen3-4B-Instruct-2507
PORT=${PORT:-8000}
RANK=${RANK:-16}
RUN_DIR=$ROOT/.cache/e13/lora/runB
if [[ -z "${ADAPTER:-}" ]]; then
  e=$("$VPY" -c "import json; print(json.load(open('$RUN_DIR/meta.json'))['best_epoch_by_val_loss'])")
  ADAPTER=$RUN_DIR/epoch-$e
fi
[[ -f $ADAPTER/adapter_config.json ]] || { echo "no adapter at $ADAPTER"; exit 1; }
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]]; then
  echo "STOPPED: the GPU is in use by another process"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  exit 1
fi
path=$("$VPY" -c "from e1.open_models import snapshot; print(snapshot('$BASE', download=False))")
echo "serving $BASE + $ADAPTER as qwen3-4b-e13 on 127.0.0.1:$PORT"
echo "app: LOCAL_LLM_URL=http://127.0.0.1:$PORT/v1 CHAT_MODEL=local:qwen3-4b-e13"
exec "$VPY" -m vllm.entrypoints.openai.api_server --model "$path" --served-model-name qwen3-4b-instruct-2507 \
  --host 127.0.0.1 --port "$PORT" --max-model-len 16384 --gpu-memory-utilization 0.88 --max-num-seqs 8 \
  --enable-lora --max-lora-rank "$RANK" --max-loras 1 --lora-modules "qwen3-4b-e13=$ADAPTER"
