#!/bin/bash
# Train mjlab's stock G1 recipe once more, keeping the ONNX policy exported at every checkpoint
# save, so `creature-lab robots watch` can test each one and chart robustness over training.
#
#   WORK=~/mjlab-g1-watch VENV=~/mjlab-venv bash train_for_watch.sh
#
# Needs Linux or WSL with an NVIDIA GPU. It is meant to run unattended and politely:
#   WAIT_FOR=FILE      wait until this file exists (another job says the GPU is free)
#   MIN_FREE_MB=14000  then wait until this much GPU memory is free
#   ITERS=1500         training iterations (the recipe's own; one export every 50)
# It writes everything under $WORK: chain.log, logs/ (mjlab's), exports/ (one .onnx per save),
# and the marker train.done (or train.failed). The Python environment is made once in $VENV.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HOME/mjlab-g1-watch}
VENV=${VENV:-$HOME/mjlab-venv}
WAIT_FOR=${WAIT_FOR:-}
MIN_FREE_MB=${MIN_FREE_MB:-14000}
ITERS=${ITERS:-1500}
mkdir -p "$WORK/logs" "$WORK/exports"
exec >>"$WORK/chain.log" 2>&1
log() { echo "$(date -Is) $*"; }
fail() { log "FAILED: $*"; touch "$WORK/train.failed"; exit 1; }
rm -f "$WORK/train.done" "$WORK/train.failed"

if [ -n "$WAIT_FOR" ]; then
  log "waiting for $WAIT_FOR"
  until [ -f "$WAIT_FOR" ]; do sleep 60; done
fi
log "waiting for $MIN_FREE_MB MiB of free GPU memory"
until free=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}') && [ "${free:-0}" -ge "$MIN_FREE_MB" ]; do sleep 60; done
log "GPU memory free: ${free} MiB"

if [ ! -x "$VENV/bin/python" ]; then
  log "making the Python environment in $VENV"
  python3 -m venv "$VENV" >/dev/null 2>&1 || {
    log "no ensurepip: installing python3-venv from the Ubuntu archive"
    { apt-get update -qq && apt-get install -y -qq python3-venv; } >/dev/null 2>&1       || fail "could not install python3-venv (apt-get update / install)"
    rm -rf "$VENV"
    python3 -m venv "$VENV" || fail "python3 -m venv"
  }
  "$VENV/bin/python" -m pip install --upgrade pip || fail "pip upgrade"
  "$VENV/bin/python" -m pip install mjlab==1.6.0 onnx || fail "pip install mjlab==1.6.0 onnx"
fi
"$VENV/bin/python" -c "import torch, mjlab; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" || fail "torch or mjlab does not import"

export MUJOCO_GL=egl
cd "$WORK"
"$VENV/bin/python" "$HERE/copy_exports.py" "$WORK/logs" "$WORK/exports" --stop-file "$WORK/train.done" > "$WORK/copier.log" 2>&1 &
COPIER=$!
log "training $ITERS iterations (seed 7, 2048 robots)"
"$VENV/bin/python" "$HERE/train_shoved.py" Mjlab-Velocity-Flat-Unitree-G1 \
  --env.scene.num-envs 2048 --agent.max-iterations "$ITERS" \
  --env.seed 7 --agent.seed 7 --agent.run-name chart --agent.logger tensorboard \
  >> "$WORK/train.log" 2>&1
status=$?
log "training exited with $status"
touch "$WORK/train.done"
wait "$COPIER"
log "kept $(ls "$WORK/exports" | wc -l) exported policies"
[ "$status" -eq 0 ] || { touch "$WORK/train.failed"; exit 1; }
log "done"
