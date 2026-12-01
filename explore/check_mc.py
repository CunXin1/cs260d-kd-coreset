"""Check the shared-context MC scorer against the flat one (itself checked against runner.score_mc)."""
import collections
import sys
import time

from lib import eval_mc, eval_mc_flat, load, log, mc_items

model, tok = load()
items = mc_items()
by = collections.defaultdict(list)
for it in items:
    by[it["source"].split("/")[0]].append(it)
sub = [it for src in by.values() for it in src[:40]]
t = time.time()
a = eval_mc(model, tok, sub)
ta = time.time() - t
t = time.time()
b = eval_mc_flat(model, tok, sub)
tb = time.time() - t
diff = [i for i in a if a[i] != b[i]]
log(f"shared vs flat on {len(sub)} items ({dict((k, min(40, len(v))) for k, v in by.items())}): "
    f"{len(diff)} disagreements {diff}; shared {ta:.1f}s, flat {tb:.1f}s; acc {sum(a.values()) / len(a):.3f}")
sys.exit(1 if len(diff) > 3 else 0)
