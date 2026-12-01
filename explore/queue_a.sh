#!/bin/bash
# Phase A/B: width 20% (team baseline vs. sequential + reconstruction variants) and depth 20% (skip vs. linear).
set -e
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
$PY -u check_mc.py
$PY -u run.py --tag w20_team_bias --method width --engine oneshot --recon bias
$PY -u run.py --tag w20_seq_bias --select wanda --recon bias
$PY -u run.py --tag w20_seq_ls --select wanda --recon ls
$PY -u run.py --tag w20_obs_ls --select obs --recon ls
$PY -u run.py --tag w20_seq_lsg --select wanda --recon lsg
$PY -u run.py --tag d20_skip --method depth --replace none
$PY -u run.py --tag d20_lin --method depth --replace linear
$PY -u run.py --tag d20_lin_global --method depth --replace linear --fit global
echo "queue_a done"
