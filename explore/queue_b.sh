#!/bin/bash
# Phase B: build on lsg (best in A2). Layer allocation, calibration noise, more data, 30% width, real generation.
set -e
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
$PY -u run.py --tag w20_obs_lsg --select obs --damp 1.0 --recon lsg
$PY -u alloc.py --target 0.2 --alphas 0.5 1.0
$PY -u run.py --tag w20_lsg_a0.5 --recon lsg --keep_counts ../results/explore_mac/alloc_t0.2_a0.5.json
$PY -u run.py --tag w20_lsg_a1.0 --recon lsg --keep_counts ../results/explore_mac/alloc_t0.2_a1.0.json
$PY -u run.py --tag w20_lsg_seed1 --recon lsg --calib_seed 1
$PY -u run.py --tag w20_lsg_n128 --recon lsg --n_calib 128
$PY -u run.py --tag w30_team_bias --target 0.3 --engine oneshot --recon bias
$PY -u run.py --tag w30_lsg --target 0.3 --recon lsg
$PY -u run.py --tag w20_team_bias_gen --engine oneshot --recon bias --gen
$PY -u run.py --tag w20_lsg_gen --recon lsg --gen
echo "queue_b done"
