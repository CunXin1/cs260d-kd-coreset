"""Run model-written programs (code + unit tests) in a separate Python process with a timeout.

Each program runs in a fresh temporary directory with `python -I`, so it cannot import project files. This is
the usual HumanEval/MBPP protocol. It works on Windows, unlike lm-eval's code_eval metric.
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor


def run_program(program, timeout=10.0):
    """True if `program` exits with status 0 within `timeout` seconds."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def run_programs(programs, timeout=10.0, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: run_program(p, timeout), programs))
