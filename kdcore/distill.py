"""Knowledge-distillation recovery of a pruned student from its dense teacher."""
import math
import time

import torch
import torch.nn.functional as F


def distill(student, teacher, data, device, weights=None, steps=150, batch_size=4, lr=1e-4,
            warmup=15, seed=0, log_every=25, log=print):
    """Train `student` to match `teacher` on `data` (n, L) with a per-token KL(p_t || p_s) loss.

    Every method gets the same number of steps (equal compute); minibatches cycle through
    shuffled epochs of `data`. Optional per-sequence `weights` (e.g. CRAIG cluster sizes)
    are normalized to mean 1 and multiply each sequence's loss.
    """
    teacher.eval()
    student.eval()  # disables dropout; gradients still flow
    for p in student.parameters():
        p.requires_grad_(True)
    w = torch.ones(len(data)) if weights is None else weights.float() / weights.float().mean()
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    order, t0, history = [], time.time(), []
    for step in range(steps):
        while len(order) < batch_size:
            order += torch.randperm(len(data), generator=g).tolist()
        idx, order = order[:batch_size], order[batch_size:]
        x = data[idx].to(device)
        with torch.no_grad():
            log_pt = teacher(x).logits.float().log_softmax(-1)
        log_ps = student(x).logits.float().log_softmax(-1)
        kl_per_seq = F.kl_div(log_ps, log_pt, log_target=True, reduction="none").sum(-1).mean(-1)
        loss = (kl_per_seq * w[idx].to(device)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0:
            history.append((step + 1, loss.item()))
            log(f"    step {step + 1:4d}  kd loss {loss.item():.4f}  {(time.time() - t0) / (step + 1):.2f}s/step")
    return history
