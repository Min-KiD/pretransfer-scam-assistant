# Sourced by deploy/gpu/start.sh and stop.sh: the GPU box's settings and STATE_DIR.
# Settings come from the environment, else from GPU_ENV (default deploy/gpu/gpu.env): KEY=VALUE lines read as text,
# not run by the shell, so a value with spaces needs no quotes (surrounding quotes are dropped) and $HOME expands.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
GPU_ENV=${GPU_ENV:-$REPO/deploy/gpu/gpu.env}
if [[ -f $GPU_ENV ]]; then
  while IFS= read -r line || [[ -n $line ]]; do
    [[ $line =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    k=${BASH_REMATCH[2]} v=${BASH_REMATCH[3]}
    v=${v%"${v##*[![:space:]]}"}
    if [[ $v =~ ^\"(.*)\"$ || $v =~ ^\'(.*)\'$ ]]; then v=${BASH_REMATCH[1]}; fi
    v=${v//\$HOME/$HOME}
    [[ -n ${!k+x} ]] || export "$k=$v"
  done <"$GPU_ENV"
  unset line k v
fi
if [[ -z ${STATE_DIR:-} ]]; then
  if [[ -d /workspace && -w /workspace ]]; then STATE_DIR=/workspace/pretransfer-gpu; else STATE_DIR=$REPO/.cache/gpu; fi
fi
