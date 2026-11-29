"""Per-sequence features of the candidate pool, used by the selection methods.

For the KD loss KL(p_t || p_s) the gradient w.r.t. the student logits is (p_s - p_t),
the exact analogue of CRAIG's (p - y) for cross-entropy. Back-propagating once more through
the LM head gives a d-dimensional proxy  g = W_lm^T (p_s - p_t)  per token; we average it over
the tokens of a sequence.
"""
import torch


@torch.no_grad()
def kd_features(teacher, student, pool, device, batch_size=4):
    teacher.eval()
    student.eval()
    W = student.lm_head.weight.float()  # (V, d), tied with the input embedding in OPT
    grads, kls, embs = [], [], []
    for i in range(0, len(pool), batch_size):
        x = pool[i:i + batch_size].to(device)
        t_out = teacher(x, output_hidden_states=True)
        log_pt = t_out.logits.float().log_softmax(-1)
        log_ps = student(x).logits.float().log_softmax(-1)
        pt = log_pt.exp()
        kls.append((pt * (log_pt - log_ps)).sum(-1).mean(-1).cpu())           # (b,)
        grads.append(((log_ps.exp() - pt) @ W).mean(1).cpu())                  # (b, d)
        embs.append(t_out.hidden_states[-1].float().mean(1).cpu())             # (b, d)
    return {"grad": torch.cat(grads), "kl": torch.cat(kls), "emb": torch.cat(embs)}
