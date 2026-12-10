#!/bin/zsh
# Start or resume dual-decoder training, detached and kept awake.
# Safe to rerun after a crash or reboot: finished folds are skipped.
# Progress: tail -f dual_decoders.log
cd "$(dirname "$0")/.."
if pgrep -f "scripts/train_dual_decoders.py" >/dev/null; then
  echo "Already running."; exit 0
fi
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONUNBUFFERED=1
nohup caffeinate -is ~/miniforge3/envs/bci/bin/python scripts/train_dual_decoders.py \
  >> dual_decoders.log 2>&1 &
echo "Started (pid $!). Follow with: tail -f dual_decoders.log"
