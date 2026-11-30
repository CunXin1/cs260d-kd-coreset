"""Recover a pruned model with bf16 LoRA on stored teacher answers (sequence-level KD, optionally plus top-k KL).

    model, tok = load_model(name); apply_recipe(model, recipe)
    model = add_lora(model, r=16)
    train(model, tok, examples(tok, pool_records, teacher_records), epochs=1)
    finalize(model, recipe)                         # merge LoRA; for N:M recipes, re-apply the sparsity mask

Loss on the answer tokens only: cross-entropy to the teacher's tokens, plus `kd_weight` times the KL from the
teacher's stored top-k distribution (renormalized over its k tokens) to the student. No QLoRA: 4-bit weights would
add damage of their own. LoRA goes on every linear of the live decoder layers and nowhere else (not on the
vision / audio towers of the multimodal checkpoints).

Also here: per-prompt damage scores for data selection (`score_prompts`): the pruned student's NLL of the teacher
answer minus the teacher's own, and a prompt embedding (mean last hidden state of the student).
"""
import math
import random

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from ..eval.runner import _with_bos, build_prompt
from ..pruning import semistructured
from ..pruning.arch import block_linears, live_layers, model_device


def lora_targets(model):
    """Full names of every linear in the live decoder layers."""
    wanted = {id(m) for _, l in live_layers(model) for _, m in block_linears(l)}
    return [n for n, m in model.named_modules() if id(m) in wanted]


def add_lora(model, r=16, alpha=32, dropout=0.05):
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                             target_modules=lora_targets(model), bias="none"))
    for p in model.parameters():  # LoRA weights in fp32 for stable Adam updates; the base stays bf16
        if p.requires_grad:
            p.data = p.data.float()
    return model


def examples(tok, records, teacher, max_len=1024, correct_only=True):
    """Training examples for pool `records` that have a stored teacher answer. Each: input ids (prompt + answer),
    the answer start, and the teacher's top-k for the answer tokens. `correct_only` drops answers that
    disagree with the pool's gold answer (when it has one)."""
    out = []
    for r in records:
        t = teacher.get(r["id"])
        if t is None or (correct_only and t["correct"] is False):
            continue
        prompt = _with_bos(tok, tok(build_prompt(tok, r), add_special_tokens=False).input_ids)
        n = min(len(t["answer_ids"]), max_len - len(prompt))
        if n <= 0:
            continue
        out.append({"id": r["id"], "input_ids": torch.tensor(prompt + t["answer_ids"][:n].tolist()),
                    "start": len(prompt), "topk_ids": t["topk_ids"][:n].long(),
                    "topk_logprobs": t["topk_logprobs"][:n].float()})
    return out


def _loss(model, ex, kd_weight):
    device = model_device(model)
    x = ex["input_ids"][None].to(device)
    s = ex["start"]
    logits = model(input_ids=x).logits[0, s - 1:-1].float()     # predictions for the answer tokens
    logp = logits.log_softmax(-1)
    target = x[0, s:]
    ce = F.nll_loss(logp, target)
    if not kd_weight:
        return ce
    t_lp = ex["topk_logprobs"].to(device)
    t_p = t_lp.softmax(-1)                                       # teacher top-k, renormalized
    kl = (t_p * (t_p.clamp_min(1e-12).log() - logp.gather(1, ex["topk_ids"].to(device)))).sum(-1).mean()
    return ce + kd_weight * kl


def train(model, tok, data, epochs=1, lr=2e-4, grad_accum=8, kd_weight=0.0, warmup=0.03, seed=0,
          gradient_checkpointing=True, log=print):
    """One example per forward pass (sequences differ a lot in length), `grad_accum` examples per update."""
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total = math.ceil(len(data) * epochs / grad_accum)
    n_warm = max(1, int(warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min((step + 1) / n_warm, 0.5 * (
        1 + math.cos(math.pi * min(1.0, (step - n_warm) / max(1, total - n_warm))))))
    rng = random.Random(seed)
    order = [i for _ in range(math.ceil(epochs)) for i in rng.sample(range(len(data)), len(data))]
    order = order[:int(len(data) * epochs)]
    history, running = [], 0.0
    for k, i in enumerate(order):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = _loss(model, data[i], kd_weight) / grad_accum
        loss.backward()
        running += loss.item()
        if (k + 1) % grad_accum == 0 or k + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            history.append(round(running, 4))
            if len(history) % 20 == 0 or k + 1 == len(order):
                log(f"  step {len(history)}/{total}  loss {sum(history[-20:]) / len(history[-20:]):.4f}")
            running = 0.0
    model.eval()
    if gradient_checkpointing:
        model.gradient_checkpointing_disable()
    return history


def finalize(model, recipe=None):
    """Merge LoRA into the weights. For N:M recipes the merged update is dense, so re-apply the mask to keep the
    model truly N:M sparse (otherwise its 2:4 speed-up would be lost)."""
    model = model.merge_and_unload()
    if recipe is not None and ":" in recipe["method"]:
        semistructured.apply(model, recipe["masks"])
    model.config.use_cache = True
    return model


def load_recovered(model, adapter_dir, recipe=None):
    """Load a saved adapter onto an already pruned model and finalize it."""
    return finalize(PeftModel.from_pretrained(model, adapter_dir), recipe)


@torch.no_grad()
def score_prompts(model, data):
    """Per example: damage = student NLL of the teacher answer minus the teacher's own (both per token),
    and an embedding = mean of the student's last hidden state over the prompt. The teacher's NLL of its
    greedy token is minus the top-1 stored log-prob."""
    model.eval()
    device = model_device(model)
    out = {}
    for ex in data:
        x = ex["input_ids"][None].to(device)
        s = ex["start"]
        o = model(input_ids=x, output_hidden_states=True)
        logp = o.logits[0, s - 1:-1].float().log_softmax(-1)
        student = -logp.gather(1, x[0, s:, None]).mean().item()
        teacher = -ex["topk_logprobs"][:, 0].mean().item()
        out[ex["id"]] = {"damage": student - teacher, "embedding": o.hidden_states[-1][0, :s].float().mean(0).cpu()}
    return out
