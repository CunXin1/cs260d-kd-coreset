"""One-shot (no training) unstructured pruning of OPT-125M: how much does calibration data matter?

Examples:
  python scripts/oneshot_calibration.py --method magnitude
  python scripts/oneshot_calibration.py --method sparsegpt --nsamples 16 128
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdcore.data import wikitext_test, wikitext_train_chunks  # noqa: E402
from kdcore.evaluate import perplexity  # noqa: E402
from kdcore.sparsegpt import magnitude_prune, sparsegpt_prune  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="facebook/opt-125m")
p.add_argument("--method", choices=["sparsegpt", "magnitude", "dense"], default="sparsegpt")
p.add_argument("--nsamples", type=int, nargs="+", default=[16, 128])
p.add_argument("--sparsity", type=float, default=0.5)
p.add_argument("--seqlen", type=int, default=2048)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else
               ("cuda" if torch.cuda.is_available() else "cpu"))
args = p.parse_args()
dev = torch.device(args.device)
tok = AutoTokenizer.from_pretrained(args.model)
test = wikitext_test(tok, length=args.seqlen)  # full WikiText-2 test set


def load():
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    m.config.use_cache = False
    return m


if args.method == "dense":
    print(f"dense ppl {perplexity(load().to(dev), test, dev):.2f}")
elif args.method == "magnitude":
    m = magnitude_prune(load(), args.sparsity).to(dev)
    print(f"magnitude {args.sparsity:.0%} ppl {perplexity(m, test, dev):.2f}")
else:
    for n in args.nsamples:
        m = load()
        calib = [c[None] for c in wikitext_train_chunks(tok, n, args.seqlen, args.seed)]
        t = time.time()
        sparsegpt_prune(m, calib, args.sparsity, dev)
        tp = time.time() - t
        print(f"sparsegpt {args.sparsity:.0%}, {n} calib seqs: ppl {perplexity(m, test, dev):.2f} "
              f"(prune {tp:.0f}s)", flush=True)
