#!/bin/bash
# Reprioritized after A2: noise first, then depth correction and hybrids, then the rest of queue B.
set -e
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
while pgrep -f "run.py --tag" >/dev/null; do sleep 10; done   # let the running job finish
$PY -u run.py --tag w20_lsg_seed1 --recon lsg --calib_seed 1
$PY -u run.py --tag d20_lin_corr --method depth --replace linear --correct
$PY -u run.py --tag h3_lin_lsg --method hybrid --n_layers 3 --replace linear
$PY -u run.py --tag h2_lin_lsg --method hybrid --n_layers 2 --replace linear
$PY -u run.py --tag d20_skip_corr --method depth --replace none --correct
$PY -u run.py --tag w20_team_bias_gen --engine oneshot --recon bias --gen
$PY -u run.py --tag w20_lsg_gen --recon lsg --gen
$PY -u alloc.py --target 0.2 --alphas 0.5 1.0
$PY -u run.py --tag w20_lsg_a0.5 --recon lsg --keep_counts ../results/explore_mac/alloc_t0.2_a0.5.json
$PY -u run.py --tag w20_lsg_n128 --recon lsg --n_calib 128
$PY -u run.py --tag w30_team_bias --target 0.3 --engine oneshot --recon bias
$PY -u run.py --tag w30_lsg --target 0.3 --recon lsg
echo "queue_c done"
