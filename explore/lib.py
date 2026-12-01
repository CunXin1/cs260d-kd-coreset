"""Mac exploration (Apple MPS, 16GB): how to get the most out of a pruned Qwen3-1.7B.

Fast evaluation loop, about 10 minutes per configuration:
  - mc:   all 570 multiple-choice items of the 1,000-question suite (knowledge 210, reasoning 160, language 200),
          log-likelihood scoring, as in kdcore/eval/runner.py.
  - fid:  teacher-forced fidelity on 84 held-out dense chat answers (12 per capability, from the Mac teacher set):
          mean token KL(dense top-20 || pruned) and greedy-token agreement. A proxy for the generative categories,
          whose real evaluation takes 30+ minutes on the Mac.
Finalists also get real generation on a subset (gen_eval): calculation 50, math 40, code 40.
"kept" = of the items the dense model gets right, the share the pruned model still gets right (as in the damage map).
"""
import collections
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdcore.eval.runner import _with_bos, build_prompt, evaluate_suite, generate, score_mc  # noqa: E402
from kdcore.eval.suite import load_suite  # noqa: E402
from kdcore.pruning import load_model  # noqa: E402
from kdcore.pruning.arch import decoder_layers, live_layers, model_device  # noqa: E402
from kdcore.pruning.stats import block_params  # noqa: E402
from kdcore.recovery.pool import load_pool  # noqa: E402
from kdcore.recovery.teacher_mac import answer_logits, answer_topk, free_memory  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
SLUG = MODEL.replace("/", "__")
DEV = "mps" if torch.backends.mps.is_available() else "cuda"
OUT = ROOT / "results" / "explore_mac"
CK = ROOT / "checkpoints" / "explore_mac"
OUT.mkdir(parents=True, exist_ok=True)
CK.mkdir(parents=True, exist_ok=True)
CAPS = ["knowledge", "reasoning", "language", "math", "calculation", "code", "instruction"]
MC_CATS = ["knowledge", "reasoning", "language"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load():
    model, tok = load_model(MODEL, device=DEV)
    return model, tok


# ------------------------------------------------------------------ calibration pool (chat format)

def chat_pool(model=None, tok=None, per_cap=40, seed=0, max_new_tokens=256, batch=16):
    """Recovery-pool prompts (train splits) answered by the dense model in its chat template, kept per record so
    calibration can be selected per sample. Cached; needs the dense model the first time."""
    path = CK / f"chatpool_{per_cap}x7_s{seed}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    pool, rng = load_pool(), random.Random(seed)
    records = [r for c in CAPS for r in rng.sample([r for r in pool if r["capability"] == c], per_cap)]
    prompts = [build_prompt(tok, r) for r in records]
    t = time.time()
    answers = []
    for b in range(0, len(prompts), batch):  # one batch per call, then release MPS cache (it keeps every KV copy)
        answers += generate(model, tok, prompts[b:b + batch], max_new_tokens, batch_size=batch)
        free_memory()
        log(f"  chat pool: {len(answers)}/{len(prompts)} answered ({(time.time() - t) / 60:.1f} min)")
    eot = [tok.eos_token_id] if tok.eos_token_id is not None else []
    out = [{"id": r["id"], "capability": r["capability"],
            "ids": _with_bos(tok, tok(p + a, add_special_tokens=False).input_ids) + eot,
            "n_prompt": len(_with_bos(tok, tok(p, add_special_tokens=False).input_ids))}
           for r, p, a in zip(records, prompts, answers)]
    torch.save(out, path)
    log(f"chat pool: {len(out)} records, {sum(len(o['ids']) for o in out)} tokens ({(time.time() - t) / 60:.1f} min)")
    return out


def pack(seqs, n=64, seq_len=512, seed=0):
    """Concatenate token lists (in the given order) into (n, seq_len) chunks; raises if there are too few tokens."""
    ids = [t for s in seqs for t in s]
    m = len(ids) // seq_len
    assert m >= n, f"only {m} chunks of {seq_len} tokens, need {n}"
    return torch.tensor(ids[:n * seq_len]).view(n, seq_len)


def calib_from_pool(pool, n=64, seq_len=512, seed=0, records=None):
    """Default chat calibration: records in a seeded random order (or the given ones), packed into n chunks."""
    recs = list(records) if records is not None else list(pool)
    if records is None:
        random.Random(seed).shuffle(recs)
    return pack([r["ids"] for r in recs], n, seq_len)


# ------------------------------------------------------------------ evaluation

def mc_items():
    return [it for it in load_suite() if it["type"] == "mc"]


@torch.no_grad()
def eval_mc_slow(model, tok, items):
    model.eval()
    return {it["id"]: bool(score_mc(model, tok, it)["correct"]) for it in items}


def _mc_decide(items, ll):
    out = {}
    for a, it in enumerate(items):
        scores = [ll[(a, k)] / (len(it["pairs"][k][1]) if it["norm"] else 1) for k in range(len(it["pairs"]))]
        out[it["id"]] = max(range(len(scores)), key=scores.__getitem__) == it["answer"]
    return out


@torch.no_grad()
def eval_mc(model, tok, items, group=8):
    """Same scoring as runner.score_mc. Items whose choices share one context (MMLU, ARC, HellaSwag) run the
    context once and the choices on top of its KV cache (3x fewer tokens); the rest go through eval_mc_flat."""
    model.eval()
    shared = [it for it in items if len({c for c, _ in it["pairs"]}) == 1]
    out = eval_mc_flat(model, tok, [it for it in items if len({c for c, _ in it["pairs"]}) > 1])
    dev = model_device(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    base, head = model.model, model.lm_head
    enc = [(_with_bos(tok, tok(it["pairs"][0][0], add_special_tokens=False).input_ids),
            [tok(c, add_special_tokens=False).input_ids for _, c in it["pairs"]]) for it in shared]
    order = sorted(range(len(shared)), key=lambda a: len(enc[a][0]))
    ll = {}
    for g in range(0, len(order), group):
        idx = order[g:g + group]
        ctxs = [enc[a][0] for a in idx]
        Lc = max(map(len, ctxs))
        x = torch.tensor([[pad] * (Lc - len(c)) + c for c in ctxs], device=dev)
        m = torch.tensor([[0] * (Lc - len(c)) + [1] * len(c) for c in ctxs], device=dev)
        o = base(input_ids=x, attention_mask=m, use_cache=True)
        first = head(o.last_hidden_state[:, -1]).float().log_softmax(-1)  # predicts each choice's first token
        cache = o.past_key_values
        rows = [(r, k) for r, a in enumerate(idx) for k in range(len(enc[a][1]))]
        sel = torch.tensor([r for r, _ in rows], device=dev)
        cache.reorder_cache(sel)
        conts = [enc[idx[r]][1][k] for r, k in rows]
        Lt = max(map(len, conts))
        tok_ll = [first[r, c[0]].item() for (r, _), c in zip(rows, conts)]
        if Lt > 1:
            y = torch.tensor([c + [pad] * (Lt - len(c)) for c in conts], device=dev)
            m2 = torch.cat([m[sel], torch.tensor([[1] * len(c) + [0] * (Lt - len(c)) for c in conts], device=dev)], 1)
            h = base(input_ids=y, attention_mask=m2, past_key_values=cache, use_cache=True).last_hidden_state
            pr = torch.cat([torch.full((len(c) - 1,), j) for j, c in enumerate(conts)]).to(dev)
            pc = torch.cat([torch.arange(len(c) - 1) for c in conts]).to(dev)
            tg = torch.cat([torch.tensor(c[1:], dtype=torch.long) for c in conts]).to(dev)
            if len(tg):
                lp = head(h[pr, pc]).float().log_softmax(-1)[torch.arange(len(tg), device=dev), tg].cpu()
                pos = 0
                for j, c in enumerate(conts):
                    tok_ll[j] += lp[pos:pos + len(c) - 1].sum().item()
                    pos += len(c) - 1
        for (r, k), v in zip(rows, tok_ll):
            ll[(idx[r], k)] = v
        del o, cache
    out.update(_mc_decide(shared, ll))
    return {it["id"]: out[it["id"]] for it in items}


@torch.no_grad()
def eval_mc_flat(model, tok, items, token_budget=12288):
    """Same scoring as runner.score_mc (sum of continuation log-probs, optionally divided by the continuation's
    character length), but many choices per forward pass, and the LM head only at continuation positions."""
    model.eval()
    if not items:
        return {}
    seqs = []  # (item index, choice, ids, n_ctx, n_cont)
    for a, it in enumerate(items):
        for k, (ctx, cont) in enumerate(it["pairs"]):
            c = _with_bos(tok, tok(ctx, add_special_tokens=False).input_ids)
            t = tok(cont, add_special_tokens=False).input_ids
            seqs.append((a, k, c + t, len(c), len(t)))
    order = sorted(range(len(seqs)), key=lambda s: len(seqs[s][2]))
    ll = {}
    dev = model_device(model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    base, head = model.model, model.lm_head
    b = 0
    while b < len(order):
        L = len(seqs[order[b]][2])
        e = b
        while e < len(order) and (e - b + 1) * len(seqs[order[e]][2]) <= token_budget:
            e += 1
        e = max(e, b + 1)
        batch = [seqs[s] for s in order[b:e]]
        L = max(len(s[2]) for s in batch)
        x = torch.tensor([s[2] + [pad] * (L - len(s[2])) for s in batch], device=dev)
        mask = torch.tensor([[1] * len(s[2]) + [0] * (L - len(s[2])) for s in batch], device=dev)
        h = base(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
        rows = torch.cat([torch.full((s[4],), r) for r, s in enumerate(batch)]).to(dev)
        cols = torch.cat([torch.arange(s[3] - 1, s[3] - 1 + s[4]) for s in batch]).to(dev)
        tgt = torch.cat([torch.tensor(s[2][s[3]:s[3] + s[4]]) for s in batch]).to(dev)
        logp = head(h[rows, cols]).float().log_softmax(-1)
        tok_ll = logp[torch.arange(len(tgt), device=dev), tgt].cpu()
        pos = 0
        for s in batch:
            ll[(s[0], s[1])] = tok_ll[pos:pos + s[4]].sum().item()
            pos += s[4]
        b = e
    return _mc_decide(items, ll)


def fid_data(n_per_cap=12):
    """Held-out dense answers (with top-20 log-probs) for the fidelity proxy; the first n per capability by id.
    The 84 examples are frozen in results/explore_mac/fid84_<model>.pt so the proxy runs on any machine."""
    frozen = OUT / f"fid84_{SLUG}.pt"
    if frozen.exists() and n_per_cap == 12:
        return torch.load(frozen, weights_only=False)
    data = torch.load(CK.parent / "teacher_mac" / f"{SLUG}_n240_s0_k20.pt", weights_only=False)["data"]
    by = collections.defaultdict(list)
    for ex in sorted(data, key=lambda e: e["id"]):
        by[ex["capability"]].append(ex)
    return [ex for c in CAPS for ex in by[c][:n_per_cap]]


@torch.no_grad()
def fidelity(model, data):
    """Per capability: mean token KL(dense top-20 renormalized || model) and greedy-token agreement."""
    model.eval()
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for ex in data:
        lg = answer_logits(model, ex["prompt_ids"], ex["answer_ids"]).float()
        logp = lg.log_softmax(-1)
        q = ex["topk_logp"].float().to(lg.device).softmax(-1)
        rows = torch.arange(len(lg), device=lg.device)[:, None]
        kl = (q * (q.clamp_min(1e-12).log() - logp[rows, ex["topk_ids"].long().to(lg.device)])).sum(-1).mean()
        agree = (lg.argmax(-1).cpu() == torch.tensor(ex["answer_ids"])).float().mean()
        a = acc[ex["capability"]]
        a[0] += kl.item()
        a[1] += agree.item()
        a[2] += 1
    out = {c: {"kl": round(v[0] / v[2], 4), "agree": round(v[1] / v[2], 4)} for c, v in acc.items()}
    out["mean"] = {k: round(sum(out[c][k] for c in acc) / len(acc), 4) for k in ("kl", "agree")}
    return out


def gen_items(n_calc=50, n_math=40, n_code=40):
    by = collections.defaultdict(list)
    for it in load_suite():
        by[it["category"]].append(it)
    return by["calculation"][:n_calc] + by["math"][:n_math] + by["code"][:n_code]


def gen_eval(model, tok, items, batch=8):
    """Generation subset, scored as in the suite; evaluated in chunks so the MPS cache can be released."""
    out = {}
    for b in range(0, len(items), 2 * batch):
        r = evaluate_suite(model, tok, items[b:b + 2 * batch], batch_size=batch, log=lambda m: None)
        out.update({k: bool(v.get("correct")) for k, v in r.items()})
        free_memory()
    return out


def kept(correct, dense, items):
    """Accuracy and kept per category, against dense per-item correctness."""
    out = {}
    cats = sorted({it["category"] for it in items}, key=lambda c: CAPS.index(c))
    for c in cats:
        ids = [it["id"] for it in items if it["category"] == c]
        ok = [i for i in ids if dense[i]]
        out[c] = {"acc": round(sum(correct[i] for i in ids) / len(ids), 4),
                  "kept": round(sum(correct[i] for i in ok) / max(1, len(ok)), 4)}
    out["mean_kept"] = round(sum(out[c]["kept"] for c in cats) / len(cats), 4)
    return out


def dense_reference(model, tok, items_mc, data_fid, items_gen=None):
    """Dense per-item correctness and fidelity on this machine (cached)."""
    path = OUT / "dense.json"
    ref = json.loads(path.read_text()) if path.exists() else {}
    if items_mc is not None and "mc" not in ref:
        ref["mc"] = eval_mc(model, tok, items_mc)
    if "fid" not in ref:
        ref["fid"] = fidelity(model, data_fid)
    if items_gen is not None and "gen" not in ref:
        ref["gen"] = gen_eval(model, tok, items_gen)
    path.write_text(json.dumps(ref))
    return ref


@torch.no_grad()
def train_set(model):
    """Dense answers + top-20 log-probs for recovery training (see recover.py); cached."""
    path = CK / "train_set_k20.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    held = {ex["id"] for ex in fid_data()}
    data = []
    for r in chat_pool():
        ans = r["ids"][r["n_prompt"]:]
        if len(ans) - 1 >= 256 or r["id"] in held:  # hit the generation limit (eot appended after a cut answer)
            continue
        ids, logp = answer_topk(model, r["ids"][:r["n_prompt"]], ans, k=20)
        data.append({"id": r["id"], "capability": r["capability"], "prompt_ids": r["ids"][:r["n_prompt"]],
                     "answer_ids": ans, "topk_ids": ids, "topk_logp": logp})
    teach = torch.load(CK.parent / "teacher_mac" / f"{SLUG}_n240_s0_k20.pt", weights_only=False)["data"]
    seen = {d["id"] for d in data}
    data += [ex for ex in teach if ex["id"] not in held and ex["id"] not in seen]
    torch.save(data, path)
    log(f"training set: {len(data)} sequences " + str({c: sum(d['capability'] == c for d in data) for c in CAPS}))
    return data



def params(model):
    return {"block_M": round(block_params(model) / 1e6, 1),
            "total_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
            "live_layers": len(live_layers(model))}


def record(row):
    with open(OUT / "runs.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


__all__ = ["ROOT", "MODEL", "SLUG", "DEV", "OUT", "CK", "CAPS", "log", "load", "chat_pool", "pack", "calib_from_pool",
           "mc_items", "eval_mc", "fid_data", "fidelity", "gen_items", "gen_eval", "kept", "dense_reference",
           "params", "record", "free_memory", "decoder_layers", "model_device"]
