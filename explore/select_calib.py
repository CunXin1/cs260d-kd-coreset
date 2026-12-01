"""Choose chat-pool records for pruning calibration; writes their ids (in packing order) to
results/explore_mac/calib_<name>.json, for run.py --calib_records.

  --mode caps    records of the given capabilities only, in random order
  --mode damage  prune once with the default calibration (prune args as in run.py), measure every pool record's
                 KL(dense top-20 || pruned) on its answer, and keep the most damaged records, most damaged first,
                 until n_calib chunks are filled. The model is then re-pruned from the dense weights on them.
  --mode mixed   like damage, but alternate most-damaged and random records (damage focus + diversity)

    python explore/select_calib.py --name gen4 --mode caps --caps math calculation code instruction
    python explore/select_calib.py --name dmg_w20 --mode damage --select wanda --recon ls
"""
import argparse
import json
import random

from kdcore.recovery import distill_mac as distill
from lib import OUT, chat_pool, free_memory, load, log, train_set
from pipeline import add_prune_args, prune_model

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--mode", choices=["caps", "damage", "mixed"], required=True)
p.add_argument("--caps", nargs="*", default=None)
add_prune_args(p)
a = p.parse_args()

pool = chat_pool()
need = a.n_calib * 512
rng = random.Random(1)
if a.mode == "caps":
    recs = [r for r in pool if r["capability"] in a.caps]
    rng.shuffle(recs)
    order, info = [r["id"] for r in recs], {}
else:
    model, tok = load()
    data = {d["id"]: d for d in train_set(model)}
    scored = [data[r["id"]] for r in pool if r["id"] in data]
    free_memory()
    model, tok, _ = prune_model(model, tok, a)
    kl = distill.kd_divergence(model, scored)
    ranked = [d["id"] for _, d in sorted(zip(kl, scored), key=lambda t: -t[0])]
    if a.mode == "mixed":
        rest = [r["id"] for r in pool if r["id"] not in set(ranked[:len(ranked) // 2])]
        rng.shuffle(rest)
        order = [x for pair in zip(ranked, rest) for x in pair]
        order = list(dict.fromkeys(order))
    else:
        order = ranked + [r["id"] for r in pool if r["id"] not in data]  # unscored (truncated) records last
    by_cap = {}
    for k, d in sorted(zip(kl, scored), key=lambda t: -t[0]):
        by_cap.setdefault(d["capability"], []).append(k)
    info = {c: round(sum(v) / len(v), 3) for c, v in by_cap.items()}
    log(f"mean KL per capability after pruning: {info}")
length = {r["id"]: len(r["ids"]) for r in pool}
chosen, total = [], 0
for i in order:
    chosen.append(i)
    total += length[i]
    if total >= need:
        break
assert total >= need, f"only {total} tokens for {need}"
cap = {r["id"]: r["capability"] for r in pool}
mix = {c: sum(cap[i] == c for i in chosen) for c in sorted(set(cap.values()))}
(OUT / f"calib_{a.name}.json").write_text(json.dumps(chosen))
(OUT / f"calib_{a.name}.info.json").write_text(json.dumps({"mode": a.mode, "records": len(chosen), "mix": mix,
                                                           "kl_by_cap": info}))
log(f"calib_{a.name}: {len(chosen)} records, mix {mix}")
