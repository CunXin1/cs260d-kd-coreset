"""Damage-aware allocation of a recovery budget (proposal §2.4).

Two decisions: how many prompts each capability gets, and which prompts within a capability.

| rule           | split across capabilities           | choice within a capability                              |
|----------------|-------------------------------------|---------------------------------------------------------|
| uniform        | equal                               | random                                                  |
| proportional   | proportional to the capability damage | random                                                |
| highest_damage | proportional                        | largest student-teacher NLL gap on the teacher answer   |
| coverage       | proportional                        | facility location over prompt embeddings, weighted by   |
|                |                                     | the NLL gap: F(S) = sum_i d_i max_{j in S} s_ij          |

Capability damage comes from the damage map: 1 - kept, where kept is the fraction of the suite items the dense
model answers correctly that the pruned model still answers correctly.
"""
import json
import random
from pathlib import Path

import torch

from ..eval.suite import load_suite
from ..pruning.recipe import tag
from ..select import facility_location

RULES = ["uniform", "proportional", "highest_damage", "coverage"]
CAPABILITIES = ["knowledge", "reasoning", "language", "math", "calculation", "code", "instruction"]
EVAL_DIR = Path(__file__).resolve().parents[2] / "results" / "eval"
COVERAGE_CANDIDATES = 4000  # facility location is O(n^2) in memory; subsample larger capabilities first


def capability_damage(name, method, target=None):
    """{capability: 1 - kept} from the damage-map results of one pruned setting."""
    def items(t):
        path = EVAL_DIR / name.replace("/", "__") / f"{t}.json"
        return json.loads(path.read_text(encoding="utf-8"))["items"]
    dense, pruned = items("dense"), items(tag(method, target))
    out = {}
    for cap in CAPABILITIES:
        solved = [it["id"] for it in load_suite(categories=[cap]) if dense[it["id"]]["correct"]]
        out[cap] = 1 - sum(pruned[i]["correct"] for i in solved) / max(1, len(solved))
    return out


def split_budget(budget, damage, rule, available):
    """Prompts per capability. Never more than `available[c]`; any shortfall goes to the other capabilities."""
    caps = [c for c in CAPABILITIES if available.get(c, 0) > 0]
    w = {c: 1.0 if rule == "uniform" else max(damage.get(c, 0.0), 1e-3) for c in caps}
    alloc, left = {c: 0 for c in caps}, budget
    while left > 0 and any(alloc[c] < available[c] for c in caps):
        open_ = [c for c in caps if alloc[c] < available[c]]
        total = sum(w[c] for c in open_)
        share = {c: w[c] / total * left for c in open_}
        for c in open_:
            alloc[c] += min(int(share[c]), available[c] - alloc[c])
        given = budget - sum(alloc.values())
        if given == left:  # rounding left a remainder: hand it out one by one, largest weight first
            for c in sorted(open_, key=lambda c: -w[c]):
                if given and alloc[c] < available[c]:
                    alloc[c] += 1
                    given -= 1
        left = given
    return alloc


def select(records, budget, rule, damage, scores=None, seed=0):
    """Choose `budget` pool records (each with a teacher answer) by `rule`. `scores` ({id: {"damage",
    "embedding"}} from train.score_prompts) is needed for highest_damage and coverage."""
    by_cap = {c: [r for r in records if r["capability"] == c] for c in CAPABILITIES}
    alloc = split_budget(budget, damage, rule, {c: len(v) for c, v in by_cap.items()})
    rng = random.Random(seed)
    chosen = []
    for cap, n in alloc.items():
        pool = by_cap[cap]
        if n == 0:
            continue
        if rule in ("uniform", "proportional"):
            chosen += rng.sample(pool, n)
        elif rule == "highest_damage":
            chosen += sorted(pool, key=lambda r: -scores[r["id"]]["damage"])[:n]
        else:
            cand = rng.sample(pool, min(len(pool), max(n, COVERAGE_CANDIDATES)))
            X = torch.stack([scores[r["id"]]["embedding"] for r in cand])
            X = (X - X.mean(0)) / (X.std(0) + 1e-6)
            d = torch.tensor([max(scores[r["id"]]["damage"], 0.0) for r in cand])
            idx, _ = facility_location(X, n, point_weights=d)
            chosen += [cand[i] for i in idx.tolist()]
    return chosen, alloc
