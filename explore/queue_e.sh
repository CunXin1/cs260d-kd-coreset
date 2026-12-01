#!/bin/bash
# After queue D: speed again, one fresh process per configuration (dense first and last), plus channel-alignment tests.
cd "$(dirname "$0")"
export PYTHONPATH=.. PYTORCH_MPS_LOW_WATERMARK_RATIO=0.6 PYTHONWARNINGS=ignore
PY=../.venv/bin/python
while pgrep -f "^/bin/bash ./queue_d.sh" >/dev/null; do sleep 20; done
for k in dense depth20_skip depth20_lin hybrid3 width20 widthk4096 widthk4608 dense; do $PY -u speed.py $k; done
echo "queue_e done"
