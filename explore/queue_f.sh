#!/bin/bash
# Rerun the two LoRA recoveries that queue D lost to memory thrashing, after the speed re-measure.
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
while pgrep -f "^/bin/bash ./queue_e.sh" >/dev/null; do sleep 20; done
$PY -u recover.py --tag h3_lin_lsg --method hybrid --n_layers 3 --replace linear --epochs 1
$PY -u recover.py --tag d20_lin_corr --method depth --replace linear --correct --epochs 1 --train_repl
echo "queue_f done"
