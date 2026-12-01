"""Offline teacher: the dense model answers recovery prompts once; the answers are stored for training.

For every prompt we keep the greedy answer tokens and, at every answer position, the teacher's top-k next-token
log-probabilities (k = 20). They cost nothing extra to record during generation and allow a KL term during
training without loading the teacher again. Teacher and student therefore never share the GPU.

Records are written in shards of `SHARD` to checkpoints/teacher/<model>/<capability>_<n>.pt (gitignored), with
an index of finished ids, so generation can be stopped and resumed. Each record:
    id, capability, answer (text), answer_ids (int32 [T]), topk_ids (int32 [T, k]), topk_logprobs (fp16 [T, k]),
    correct (bool, or None when the prompt has no gold answer)
"""
import collections
import json
import random
import re
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from ..eval.runner import NUMBER, _with_bos, auto_batch, build_prompt

ROOT = Path(__file__).resolve().parents[2]
TEACHER_DIR = ROOT / "checkpoints" / "teacher"
SHARD = 512
LETTER = re.compile(r"Answer:\**\s*\(?\**([A-E])\b")  # also matches "**Answer:** B"


SAMPLE_PER_CAPABILITY = 3000
MAX_PROMPT_CHARS = 4000  # ~1,000 tokens


def teacher_dir(name):
    return TEACHER_DIR / name.replace("/", "__")


def sample_prompts(pool, capabilities, n_per_capability, seed=0, max_chars=MAX_PROMPT_CHARS):
    """The teacher prompts: per capability, the first `n_per_capability` of one seeded draw of
    SAMPLE_PER_CAPABILITY prompts. Smaller sets are prefixes of larger ones, so every model answers the same prompts
    and a set can be extended later without discarding answers. Prompts longer than `max_chars` are dropped after
    the draw (training cuts at 1,024 tokens anyway, and a few 5k-token instruction prompts overflowed GPU memory
    into shared system memory, which on Windows slows generation by an order of magnitude instead of failing)."""
    rng = random.Random(seed)
    out = []
    for cap in capabilities:
        group = [r for r in pool if r["capability"] == cap]
        out += [r for r in rng.sample(group, min(SAMPLE_PER_CAPABILITY, len(group)))[:n_per_capability]
                if len(r["prompt"]) <= max_chars]
    return out


class TopKRecorder(LogitsProcessor):
    """Records the top-k log-probabilities of every generation step and leaves the scores unchanged."""

    def __init__(self, k):
        self.k, self.steps = k, []

    def __call__(self, input_ids, scores):
        v, i = scores.float().log_softmax(-1).topk(self.k, dim=-1)
        self.steps.append((i.to(torch.int32).cpu(), v.half().cpu()))
        return scores


def is_correct(record, answer):
    """Compare a teacher answer with the pool's gold answer: a letter for multiple choice, a number otherwise."""
    gold = record.get("gold")
    if gold is None:
        return None
    if gold in "ABCDE" and len(gold) == 1:
        m = LETTER.findall(answer)
        return bool(m) and m[-1] == gold
    text = answer.split("####", 1)[1] if "####" in answer else answer.split("Answer:")[-1]
    nums = NUMBER.findall(text)
    try:
        return bool(nums) and abs(float(nums[0 if "####" in answer else -1].replace(",", "")) - float(gold)) < 1e-6
    except ValueError:
        return False


@torch.no_grad()
def answer_batch(model, tok, records, max_new_tokens, k=20):
    """Greedy answers for a batch of pool records, with top-k log-probs per answer token."""
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    enc = [_with_bos(tok, tok(build_prompt(tok, r), add_special_tokens=False).input_ids) for r in records]
    L = max(map(len, enc))
    device = next(model.parameters()).device
    x = torch.tensor([[pad] * (L - len(e)) + e for e in enc], device=device)
    mask = torch.tensor([[0] * (L - len(e)) + [1] * len(e) for e in enc], device=device)
    rec = TopKRecorder(k)
    y = model.generate(input_ids=x, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                       pad_token_id=pad, top_p=None, top_k=None, temperature=None,
                       logits_processor=LogitsProcessorList([rec]))[:, L:].cpu()
    ids = torch.stack([s[0] for s in rec.steps], 1)       # [B, T, k]
    lps = torch.stack([s[1] for s in rec.steps], 1)
    out = []
    for b, r in enumerate(records):
        row = y[b].tolist()
        n = next((t + 1 for t, v in enumerate(row) if v in eos), len(row))  # keep the end-of-turn token
        answer = tok.decode(row[:n], skip_special_tokens=True)
        out.append({"id": r["id"], "capability": r["capability"], "answer": answer,
                    "answer_ids": torch.tensor(row[:n], dtype=torch.int32),
                    "topk_ids": ids[b, :n].clone(), "topk_logprobs": lps[b, :n].clone(),
                    "correct": is_correct(r, answer), "truncated": n == len(row) and row[-1] not in eos})
    return out


def generate(model, tok, name, records, batch_size=None, k=20, log=print):
    """Answer `records` (pool records), skipping ids already stored; returns the number of new answers.
    `batch_size=None` fills the free GPU memory (assuming prompts of up to 1,024 tokens)."""
    out_dir = teacher_dir(name)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "index.json"
    done = set(json.loads(index_path.read_text())) if index_path.exists() else set()
    todo = [r for r in records if r["id"] not in done]
    shard_no = collections.Counter(p.stem.rsplit("_", 1)[0] for p in out_dir.glob("*_*.pt"))
    n_new = 0
    for cap in dict.fromkeys(r["capability"] for r in todo):
        group = sorted((r for r in todo if r["capability"] == cap), key=lambda r: len(r["prompt"]), reverse=True)
        max_new = group[0]["max_new_tokens"]
        bs = batch_size or auto_batch(model, 1024 + max_new)
        for start in range(0, len(group), SHARD):
            chunk, answers = group[start:start + SHARD], []
            for b in range(0, len(chunk), bs):
                answers += answer_batch(model, tok, chunk[b:b + bs], max_new, k)
            torch.save(answers, out_dir / f"{cap}_{shard_no[cap]:03d}.pt")
            shard_no[cap] += 1
            done |= {a["id"] for a in answers}
            index_path.write_text(json.dumps(sorted(done)))
            n_new += len(answers)
            acc = [a["correct"] for a in answers if a["correct"] is not None]
            log(f"  {cap}: {start + len(chunk)}/{len(group)}"
                + (f", teacher correct {sum(acc) / len(acc):.2f}" if acc else ""))
    return n_new


def load_teacher(name, capabilities=None):
    """All stored teacher records for `name`, as {id: record}."""
    out = {}
    for path in sorted(teacher_dir(name).glob("*_*.pt")):
        if capabilities is None or path.stem.rsplit("_", 1)[0] in capabilities:
            out.update({r["id"]: r for r in torch.load(path, weights_only=False)})
    return out
