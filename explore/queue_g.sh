#!/bin/bash
# Fill the 2x2 (no refit / refit) x (no training / LoRA) table: generation for OBS + global refit without training.
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
while pgrep -f "^/bin/bash ./queue_f.sh" >/dev/null; do sleep 20; done
$PY -u run.py --tag w20_obs_lsg_gen --select obs --damp 1.0 --recon lsg --gen
echo "queue_g done"
