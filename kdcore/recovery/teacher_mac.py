"""Mac pilot (MPS-safe) offline teacher; the team pipeline is kdcore/recovery/teacher.py + scripts/recover.py.

Offline teacher for recovery: the dense model answers recovery prompts once, and we store its answer tokens and
its top-k next-token log-probs at every answer position. Training then needs only the student in memory.

Prompts use the same chat format as the eval suite (kdcore.eval.runner.build_prompt; Qwen3 with thinking off).
Answers keep the model's end-of-turn token, so the student also learns when to stop. Answers that hit the token
limit, or that contradict the record's gold answer (MC letter / final number), are dropped.

    records = sample_prompts(load_pool(), 1000)
    data, stats = build_teacher_set(model, tok, records)   # list of dicts with prompt_ids, answer_ids, topk_*
"""
import collections
import gc
import json
import random
import re
import time

import torch

from ..eval.runner import _with_bos, build_prompt, score_number
from ..pruning.arch import model_device
from .pool import POOL_PATH

LETTER = re.compile(r"Answer:\s*\**\s*\(?([A-J])\b")
MC_CAPABILITIES = ("knowledge", "reasoning", "language")


def free_memory():
    """Return cached allocator memory to the system. On a 16GB Mac, memory cached by generation and evaluation
    otherwise pushes the next stage into swap (training slowed from ~1 s to 27 s per sequence)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def load_pool(path=POOL_PATH):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def sample_prompts(pool, n, seed=0, capabilities=None):
    """`n` prompts split equally over the capabilities (the "uniform" allocation rule)."""
    rng = random.Random(seed)
    by_cap = collections.defaultdict(list)
    for r in pool:
        by_cap[r["capability"]].append(r)
    caps = sorted(capabilities or by_cap)
    out = []
    for j, c in enumerate(caps):
        k = n // len(caps) + (1 if j < n % len(caps) else 0)
        out += rng.sample(by_cap[c], min(k, len(by_cap[c])))
    return out


def agrees_with_gold(record, text):
    """True / False if the record has a checkable gold answer, None otherwise (code, open instructions)."""
    gold = record.get("gold")
    if gold is None or record["capability"] in ("code", "instruction"):
        return None
    if record["capability"] in MC_CAPABILITIES:
        letters = LETTER.findall(text)
        return bool(letters) and letters[-1] == gold
    return score_number({"answer": gold}, text)["correct"]


def stop_ids(model, tok):
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    if tok.eos_token_id is not None:
        eos.add(tok.eos_token_id)
    return eos


@torch.no_grad()
def generate_answers(model, tok, prompt_ids, max_new_tokens, batch_size=16):
    """Greedy answers as token lists ending with the stop token, or None where the answer hit `max_new_tokens`."""
    eos = stop_ids(model, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else min(eos)
    device = model_device(model)
    order = sorted(range(len(prompt_ids)), key=lambda i: -len(prompt_ids[i]))
    out = [None] * len(prompt_ids)
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        L = max(len(prompt_ids[i]) for i in idx)
        x = torch.tensor([[pad] * (L - len(prompt_ids[i])) + prompt_ids[i] for i in idx], device=device)
        mask = torch.tensor([[0] * (L - len(prompt_ids[i])) + [1] * len(prompt_ids[i]) for i in idx], device=device)
        y = model.generate(input_ids=x, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                           pad_token_id=pad, top_p=None, top_k=None, temperature=None)
        for k, i in enumerate(idx):
            gen = y[k, L:].tolist()
            stop = next((j for j, t in enumerate(gen) if t in eos), None)
            out[i] = gen[:stop + 1] if stop is not None else None
        del x, mask, y
        free_memory()  # the KV cache grows by concatenation; without this the allocator cache keeps every copy
    return out


def answer_logits(model, prompt_ids, answer_ids):
    """Logits that predict each answer token (one sequence, no padding). Only these positions go through the LM
    head, which keeps a (length x 150k vocab) tensor small enough for training on a laptop."""
    device = model_device(model)
    x = torch.tensor([prompt_ids + answer_ids], device=device)
    pos = torch.arange(len(prompt_ids) - 1, len(prompt_ids) + len(answer_ids) - 1, device=device)
    return model(input_ids=x, use_cache=False, logits_to_keep=pos).logits[0]


@torch.no_grad()
def answer_topk(model, prompt_ids, answer_ids, k=20):
    logp = answer_logits(model, prompt_ids, answer_ids).float().log_softmax(-1)
    v, i = logp.topk(k, dim=-1)
    return i.int().cpu(), v.half().cpu()


def build_teacher_set(model, tok, records, k=20, batch_size=16, log=print):
    """Teacher answers + top-k log-probs for `records` (pool entries). Returns (data, stats)."""
    t0 = time.time()
    prompts = [_with_bos(tok, tok(build_prompt(tok, r), add_special_tokens=False).input_ids) for r in records]
    answers = [None] * len(records)
    groups = collections.defaultdict(list)
    for j, r in enumerate(records):
        groups[r["max_new_tokens"]].append(j)
    for max_new, js in sorted(groups.items()):
        outs = generate_answers(model, tok, [prompts[j] for j in js], max_new, batch_size)
        for j, a in zip(js, outs):
            answers[j] = a
        log(f"  teacher answers: {len(js)} prompts with max {max_new} tokens ({(time.time() - t0) / 60:.1f} min)")
    data, stats = [], collections.Counter()
    for r, p, a in zip(records, prompts, answers):
        if a is None:
            stats[f"truncated/{r['capability']}"] += 1
            continue
        text = tok.decode(a, skip_special_tokens=True)
        if agrees_with_gold(r, text) is False:
            stats[f"wrong/{r['capability']}"] += 1
            continue
        ids, logp = answer_topk(model, p, a, k)
        data.append({"id": r["id"], "capability": r["capability"], "prompt_ids": p, "answer_ids": a,
                     "topk_ids": ids, "topk_logp": logp, "text": text})
        stats[f"kept/{r['capability']}"] += 1
    stats = dict(sorted(stats.items()))
    log(f"  teacher set: {len(data)} of {len(records)} kept in {(time.time() - t0) / 60:.1f} min; {stats}")
    return data, stats
