"""Score a model on the evaluation suite.

- Multiple choice is scored by log-likelihood of each continuation, with no chat template, the same for every model.
- Generative items (calculation, math, code, instruction) are greedy-decoded. Instruct models get their chat
  template, zero-shot. Models without one (the reference base models) get few-shot exemplars (fewshot.py), and
  their output is cut at the next question.
"""
import collections
import os
import re

import torch
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from .codeexec import run_programs
from .fewshot import STOP, fewshot_prompt, load_fewshot

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _with_bos(tok, ids):
    """Prepend BOS once if the tokenizer has one (Gemma needs it; Qwen has none)."""
    b = tok.bos_token_id
    return ids if b is None or (ids and ids[0] == b) else [b] + ids


def _device(model):
    return next(model.parameters()).device


# ---------------------------------------------------------------- multiple choice

@torch.no_grad()
def score_mc(model, tok, item):
    seqs, spans = [], []
    for ctx, cont in item["pairs"]:
        c = _with_bos(tok, tok(ctx, add_special_tokens=False).input_ids)
        t = tok(cont, add_special_tokens=False).input_ids
        seqs.append(c + t)
        spans.append((len(c), len(t)))
    L = max(map(len, seqs))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    x = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=_device(model))
    mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=x.device)
    logits = model(input_ids=x, attention_mask=mask, use_cache=False).logits
    lls = []
    for k, (n_ctx, n_cont) in enumerate(spans):
        tgt = x[k, n_ctx:n_ctx + n_cont]
        # log-softmax only over the continuation (a full choices x L x vocab float copy is large), and index instead of
        # gather: on Apple MPS (torch 2.11, macOS 14), gather with int64 indices over a 150k vocab aborts the process
        logp = logits[k, n_ctx - 1:n_ctx - 1 + n_cont].float().log_softmax(-1)
        ll = logp[torch.arange(n_cont, device=logp.device), tgt].sum().item()
        lls.append(ll / len(item["pairs"][k][1]) if item["norm"] else ll)
    pred = max(range(len(lls)), key=lls.__getitem__)
    return {"correct": pred == item["answer"], "pred": pred}


# ---------------------------------------------------------------- generation

def build_prompt(tok, item, fewshot=None):
    if tok.chat_template:
        kw = {"enable_thinking": False} if "qwen3" in tok.name_or_path.lower() else {}
        return tok.apply_chat_template([{"role": "user", "content": item["prompt"]}], add_generation_prompt=True,
                                       tokenize=False, **kw)
    return fewshot_prompt((fewshot or {}).get(item["source"], []), item["prompt"])


def cut_plain(out):
    """A base model keeps writing after its answer: keep the text up to the next question, and for non-code
    answers up to the first blank line (exemplar answers never contain one)."""
    out = out.split(STOP)[0]
    return out if out.lstrip().startswith("```") else out.split("\n\n")[0]


class RepetitionStop(StoppingCriteria):
    """Stops a sequence once its last `window` tokens repeat with a period of at most `max_period`, i.e. a block
    of <= 48 tokens recurs verbatim at least three times in a row. Heavily pruned models often fall into such
    loops and would otherwise run to the token limit; a looping answer is wrong either way, so this saves time
    without changing scores (checked every `every` steps to keep the overhead small)."""

    def __init__(self, prompt_len, window=96, max_period=48, every=16):
        self.prompt_len, self.window, self.max_period, self.every = prompt_len, window, max_period, every

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.prompt_len
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        W, P = self.window, self.max_period
        if n < W + P or n % self.every:
            return done
        tail = input_ids[:, -(W + P):]
        last = tail[:, P:]
        for p in range(1, P + 1):
            done |= (last == tail[:, P - p:P - p + W]).all(1)
        return done


def _kv_bytes_per_token(model):
    """K and V bytes per token (bf16), summed over the live decoder layers from their actual k_proj / v_proj
    sizes. Works for per-layer head sizes (Gemma 4) and skipped layers; an upper bound with KV sharing."""
    from ..pruning.arch import live_layers  # avoid a circular import at module load
    total = 0
    for _, layer in live_layers(model):
        k = getattr(layer.self_attn, "k_proj", None)  # None: the layer reuses an earlier layer's cache
        v = getattr(layer.self_attn, "v_proj", None) or k  # keys reused as values are still cached twice
        total += sum(p.out_features for p in (k, v) if p is not None)
    return total * 2


def auto_batch(model, seq_len, cap=32, reserve_gb=2.0, overhead=1.3):
    """Largest generation batch whose KV cache fits in the free GPU memory, at most `cap`. PyTorch's cache is
    released first: memory it holds but does not use would otherwise count as taken and shrink the batch to 1-2
    (an 8B model then needs 30+ minutes for the suite)."""
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    budget = os.environ.get("KD_GPU_GB")  # share the GPU (e.g. with a game): stay under this many GB
    if budget:
        free = min(free, float(budget) * 1e9 - torch.cuda.memory_reserved())
    per_seq = _kv_bytes_per_token(model) * seq_len * overhead
    return int(max(1, min(cap, (free - reserve_gb * 1e9) // per_seq)))


@torch.no_grad()
def generate(model, tok, prompts, max_new_tokens, batch_size=None, stop=None):
    """Greedy answers. `batch_size=None` sizes batches from free GPU memory (auto_batch)."""
    tok.padding_side = "left"
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    encoded = [_with_bos(tok, tok(p, add_special_tokens=False).input_ids) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -len(encoded[i]))
    outs = [None] * len(prompts)
    b, shrink = 0, 1
    while b < len(order):
        bs = max(1, (batch_size or auto_batch(model, len(encoded[order[b]]) + max_new_tokens)) // shrink)
        idx = order[b:b + bs]
        L = max(len(encoded[i]) for i in idx)
        x = torch.tensor([[pad] * (L - len(encoded[i])) + encoded[i] for i in idx], device=_device(model))
        mask = torch.tensor([[0] * (L - len(encoded[i])) + [1] * len(encoded[i]) for i in idx], device=x.device)
        try:
            y = model.generate(input_ids=x, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=pad, top_p=None, top_k=None, temperature=None,
                               stopping_criteria=StoppingCriteriaList([RepetitionStop(L)]),
                               **({"stop_strings": stop, "tokenizer": tok} if stop else {}))
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as e:  # OOM inside generate can surface
            if bs == 1 or "out of memory" not in str(e):                     # as either type
                raise
            del x, mask
            torch.cuda.empty_cache()
            shrink *= 2  # the estimate was too optimistic: retry this batch at half the size
            continue
        b += bs
        for k, i in enumerate(idx):
            outs[i] = tok.decode(y[k, L:], skip_special_tokens=True)
    return outs


def _to_float(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def score_number(item, out):
    """The number after '####' if there is one, otherwise the last number in the output."""
    if "####" in out:
        nums = NUMBER.findall(out.split("####", 1)[1])
        guess = nums[0] if nums else None
    else:
        nums = NUMBER.findall(out)
        guess = nums[-1] if nums else None
    g, a = (_to_float(guess) if guess else None), _to_float(item["answer"])
    return {"correct": g is not None and abs(g - a) < 1e-6, "pred": guess}


CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(out):
    m = CODE_BLOCK.search(out)
    return m.group(1) if m else out


def code_program(item, out):
    # Keep the prompt (HumanEval) / setup code (MBPP) first, so its imports stay available; the model's
    # definition of the function then overrides the docstring-only stub.
    return item["code_prefix"] + "\n" + extract_code(out) + "\n\n" + item["program_suffix"]


def score_ifeval(item, out):
    from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict
    ex = InputExample(key=0, instruction_id_list=item["instruction_id_list"], prompt=item["prompt"],
                      kwargs=item["kwargs"])
    return {"correct": bool(test_instruction_following_strict(ex, out).follow_all_instructions)}


# ---------------------------------------------------------------- driver

def evaluate_suite(model, tok, items, batch_size=None, log=print):
    """`batch_size=None` sizes generation batches from free GPU memory."""
    model.eval()
    chat = bool(tok.chat_template)
    fewshot = None if chat else load_fewshot()
    results = {}
    mc = [it for it in items if it["type"] == "mc"]
    for k, it in enumerate(mc):
        results[it["id"]] = score_mc(model, tok, it)
    if mc:
        log(f"  multiple choice: {len(mc)} items")
    gen = [it for it in items if it["type"] != "mc"]
    groups = collections.defaultdict(list)
    for it in gen:
        groups[it["max_new_tokens"]].append(it)
    for max_new, group in sorted(groups.items()):
        outs = generate(model, tok, [build_prompt(tok, it, fewshot) for it in group], max_new, batch_size,
                        stop=None if chat else [STOP])
        if not chat:
            outs = [cut_plain(o) for o in outs]
        code_items = []
        for it, out in zip(group, outs):
            if it["type"] == "number":
                results[it["id"]] = score_number(it, out)
            elif it["type"] == "ifeval":
                results[it["id"]] = score_ifeval(it, out)
            else:
                code_items.append((it, out))
            results.setdefault(it["id"], {})["output"] = out[:2000]
        if code_items:
            passed = run_programs([code_program(it, out) for it, out in code_items])
            for (it, _), ok in zip(code_items, passed):
                results[it["id"]]["correct"] = ok
        log(f"  generation (max {max_new} tokens): {len(group)} items")
    return results


def summarize(items, results):
    """Accuracy per category, and per category x difficulty."""
    acc = collections.defaultdict(list)
    for it in items:
        ok = float(results[it["id"]]["correct"])
        acc[(it["category"], "all")].append(ok)
        acc[(it["category"], it["difficulty"])].append(ok)
        acc[("overall", "all")].append(ok)
    out = {}
    for (cat, diff), v in acc.items():
        out.setdefault(cat, {})[diff] = {"acc": round(sum(v) / len(v), 4), "n": len(v)}
    return out
