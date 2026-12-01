#!/bin/bash
# Phase A2 after the LS-overfitting fix: LS shrunk toward the FLAP weights (lsp), global target (lsg), OBS with
# stronger damping, more calibration data, and depth 20% with ridge-regularized linear replacements.
set -e
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
$PY -u run.py --tag w20_lsp_l1 --recon lsp --lam 1.0
$PY -u run.py --tag w20_lsg_l1 --recon lsg --lam 1.0
$PY -u run.py --tag w20_lsp_l0.3 --recon lsp --lam 0.3
$PY -u run.py --tag w20_lsp_l1_n128 --recon lsp --lam 1.0 --n_calib 128
$PY -u run.py --tag w20_obs_d1 --select obs --recon obs --damp 1.0
$PY -u run.py --tag d20_skip --method depth --replace none
$PY -u run.py --tag d20_lin_d1 --method depth --replace linear --damp 1.0
$PY -u run.py --tag d20_lin_global_d1 --method depth --replace linear --fit global --damp 1.0
echo "queue_a2 done"
