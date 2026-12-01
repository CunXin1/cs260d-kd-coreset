#!/bin/bash
# After queue C: speed of the pruned shapes, then LoRA recovery of the main candidates.
set -e
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
while pgrep -f "^/bin/bash ./queue_c.sh" >/dev/null; do sleep 15; done
$PY -u speed.py
$PY -u recover.py --tag w20_team_bias --engine oneshot --recon bias --epochs 1 --gen
$PY -u recover.py --tag w20_obs_lsg --select obs --damp 1.0 --recon lsg --epochs 1 --gen
$PY -u recover.py --tag h3_lin_lsg --method hybrid --n_layers 3 --replace linear --epochs 1
$PY -u recover.py --tag d20_lin_corr --method depth --replace linear --correct --epochs 1 --train_repl
echo "queue_d done"
