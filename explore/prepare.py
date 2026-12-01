"""One-time setup: build the chat calibration pool and compute the dense references for fidelity and the
generation subset on this machine. (The dense MC reference is computed by the first run with the final scorer.)
The batched eval_mc was checked against runner.score_mc on 80 items: 0 disagreements (2026-11-30)."""
import time

from lib import chat_pool, dense_reference, fid_data, gen_items, load, log

model, tok = load()
chat_pool(model, tok, per_cap=40, seed=0, batch=8)
t = time.time()
ref = dense_reference(model, tok, None, fid_data())
log(f"dense reference done ({(time.time() - t) / 60:.1f} min): fidelity {ref["fid"]["mean"]}")
