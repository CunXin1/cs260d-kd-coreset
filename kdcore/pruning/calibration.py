"""Calibration data for pruning scores, and a helper to stream it through the model.

The source is selectable so the calibration-data ablation (general text vs. math vs. code) uses the same
pruning code. C4 documents 10000-12000 are disjoint from the v1 recovery pool (0-6000) and held-out set (30000-31000).
"""
import torch
from datasets import load_dataset

from ..data import c4_tokens
from .arch import model_device


def _texts(source):
    if source == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="train")
        return [q + "\n" + a for q, a in zip(ds["question"], ds["answer"])]
    if source == "code":
        ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
        return [t + "\n" + c for t, c in zip(ds["text"], ds["code"])]
    if source == "wikitext":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        return [t for t in ds["text"] if t.strip()]
    raise ValueError(f"unknown calibration source {source!r}")


def bos_first(chunks, tok):
    """Overwrite the first token of each (n, L) chunk with BOS. Gemma's outputs are garbage without a leading BOS
    (WikiText-2 perplexity > 20000), and chunks cut from a token stream rarely start with one. No-op for Qwen (no BOS)."""
    if tok.bos_token_id is None:
        return chunks
    chunks = chunks.clone()
    chunks[:, 0] = tok.bos_token_id
    return chunks


def load_calibration(tok, source="c4", n=64, seq_len=512, seed=0):
    """(n, seq_len) token chunks, sampled at random from the concatenated source text."""
    if source == "c4":
        ids = c4_tokens(tok, 10000, 12000)
    else:
        ids = torch.tensor([t for ids in tok(_texts(source)).input_ids for t in ids])
    m = ids.numel() // seq_len
    assert m >= n, f"{source}: only {m} chunks of {seq_len} tokens, need {n}"
    chunks = ids[: m * seq_len].view(m, seq_len)
    g = torch.Generator().manual_seed(seed)
    return bos_first(chunks[torch.randperm(m, generator=g)[:n]], tok)


@torch.no_grad()
def chat_calibration(model, tok, n=64, seq_len=512, seed=0, max_new_tokens=256):
    """Chat-format calibration: recovery-pool prompts (train splits, all 7 capabilities) in the model's own chat
    template, answered by the dense model itself, packed into (n, seq_len) chunks. Pruning scores then reflect
    how an instruct model is used (chat turns, answer formats), not only plain web text. Call it on the dense
    model before pruning."""
    import random

    from ..eval.runner import _with_bos, build_prompt, generate
    from ..recovery.pool import load_pool
    pool, rng = load_pool(), random.Random(seed)
    caps = list(dict.fromkeys(r["capability"] for r in pool))
    per_cap = -(-n * seq_len // 250 // len(caps))  # answers average roughly 250 tokens with their prompt
    records = [r for c in caps for r in rng.sample([r for r in pool if r["capability"] == c], per_cap)]
    rng.shuffle(records)
    prompts = [build_prompt(tok, r) for r in records]
    answers = generate(model, tok, prompts, max_new_tokens)
    eot = [tok.eos_token_id] if tok.eos_token_id is not None else []
    ids = [t for p, a in zip(prompts, answers)
           for t in _with_bos(tok, tok(p + a, add_special_tokens=False).input_ids) + eot]
    m = len(ids) // seq_len
    assert m >= n, f"chat calibration: only {m} chunks of {seq_len} tokens, need {n}"
    return bos_first(torch.tensor(ids[:n * seq_len]).view(n, seq_len), tok)


def get_calibration(model, tok, source="chat", n=64, seq_len=512):
    """Calibration chunks from any source. "chat" needs the dense model (call before pruning) and is cached in
    checkpoints/calib/, so every setting of a model is pruned with the same chunks."""
    if source != "chat":
        return load_calibration(tok, source, n=n, seq_len=seq_len)
    from pathlib import Path
    name = model.config._name_or_path.replace("/", "__")
    path = Path(__file__).resolve().parents[2] / "checkpoints" / "calib" / f"{name}_chat_{n}x{seq_len}.pt"
    if path.exists():
        return torch.load(path)
    calib = chat_calibration(model, tok, n=n, seq_len=seq_len)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(calib, path)
    return calib


@torch.no_grad()
def run_calibration(model, calib):
    """Forward every calibration chunk; forward hooks registered by the caller collect statistics."""
    device = model_device(model)
    for x in calib:
        model(input_ids=x[None].to(device), use_cache=False)
