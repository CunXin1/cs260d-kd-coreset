"""Mac pilot (MPS-safe) recovery by offline distillation: train the pruned student with LoRA on the teacher set
(teacher_mac.py). The team pipeline is kdcore/recovery/train.py + scripts/recover.py.

Loss per answer token: cross-entropy from the teacher's top-k distribution (renormalized over the k tokens) to the
student's full softmax, which equals KL(p_t^top-k || p_s) up to a constant. Prompt tokens are context only. Each
sequence counts equally (mean over its answer tokens), so the allocation of prompts across capabilities, not answer
length, decides what the student trains on.

Sequences run one at a time with gradient accumulation and only answer positions go through the LM head, so a
1.7B student trains in under 10GB (16GB laptop) as well as on the 4090.
"""
import math
import time

import torch
import torch.nn as nn

from ..pruning.arch import live_layers, model_device
from .teacher_mac import answer_logits, free_memory  # noqa: F401  (free_memory is re-exported for scripts)


def kd_token_loss(logits, topk_ids, topk_logp):
    """Per-token cross-entropy from the renormalized teacher top-k distribution to the student's softmax.
    Indexing instead of gather: gather with int64 indices over a 150k vocab aborts on Apple MPS (torch 2.11)."""
    q = topk_logp.float().softmax(-1)
    logp_s = logits.float().log_softmax(-1)
    rows = torch.arange(len(logits), device=logits.device)[:, None]
    return -(q * logp_s[rows, topk_ids.long()]).sum(-1)


@torch.no_grad()
def kd_divergence(model, data):
    """Per-sequence mean token KL(teacher top-k || student): how far the student is from the teacher on each
    example. Before training this is the "damage" signal for damage-aware data selection."""
    device = model_device(model)
    out = []
    for ex in data:
        ce = kd_token_loss(answer_logits(model, ex["prompt_ids"], ex["answer_ids"]), ex["topk_ids"].to(device),
                           ex["topk_logp"].to(device))
        q = ex["topk_logp"].float().softmax(-1)
        out.append(float((ce.cpu() + (q * q.clamp_min(1e-12).log()).sum(-1)).mean()))
    return out


def add_lora(model, r=16, alpha=32):
    """LoRA on every linear layer inside the (live) decoder layers, so vision towers and the LM head stay frozen."""
    from peft import LoraConfig, get_peft_model
    inside = {id(m) for _, layer in live_layers(model) for m in layer.modules()}
    names = sorted(n for n, m in model.named_modules() if isinstance(m, nn.Linear) and id(m) in inside)
    return get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.0, target_modules=names))


def train(model, data, epochs=2, accum=8, lr=2e-4, warmup=0.05, seed=0, grad_ckpt=False, log=print, log_every=10):
    """AdamW on the trainable (LoRA) parameters, linear warmup then cosine decay. Returns the loss history.
    `grad_ckpt` recomputes activations in the backward pass: about 40% less memory, similar speed on long sequences."""
    device = model_device(model)
    if grad_ckpt:
        model.get_base_model().gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        model.train()  # checkpointing is only active in train mode; the models here have no dropout
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = epochs * math.ceil(len(data) / accum)
    n_warm = max(1, int(warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / n_warm if s < n_warm else 0.5 * (1 + math.cos(math.pi * (s - n_warm) / max(1, total - n_warm))))
    g = torch.Generator().manual_seed(seed)
    hist, step, t0 = [], 0, time.time()
    for _ in range(epochs):
        order = torch.randperm(len(data), generator=g).tolist()
        for b in range(0, len(order), accum):
            chunk = order[b:b + accum]
            loss_sum = 0.0
            for i in chunk:
                ex = data[i]
                tok_loss = kd_token_loss(answer_logits(model, ex["prompt_ids"], ex["answer_ids"]),
                                         ex["topk_ids"].to(device), ex["topk_logp"].to(device))
                (tok_loss.mean() / len(chunk)).backward()
                loss_sum += tok_loss.mean().item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            hist.append(round(loss_sum / len(chunk), 4))
            if step % log_every == 0 or step == total:
                log(f"  step {step}/{total}  kd loss {sum(hist[-log_every:]) / len(hist[-log_every:]):.4f}  "
                    f"lr {sched.get_last_lr()[0]:.2e}  ({(time.time() - t0) / 60:.1f} min)")
    if grad_ckpt:
        model.get_base_model().gradient_checkpointing_disable()
    model.eval()
    del opt
    free_memory()
    return hist
