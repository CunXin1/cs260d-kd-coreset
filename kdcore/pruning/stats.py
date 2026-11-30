"""Size and speed measurements, so that pruning methods are compared at matched parameter removal."""
import time

import torch

from .arch import language_model, live_layers, model_device


def block_params(model, nonzero=False):
    """Parameters in the live decoder layers (no embeddings, LM head, or vision/audio towers)."""
    ps = [p for _, l in live_layers(model) for p in l.parameters()]
    return sum(int((p != 0).sum()) if nonzero else p.numel() for p in ps)


def summary(model):
    return {
        "total_params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "lm_params_M": round(sum(p.numel() for p in language_model(model).parameters()) / 1e6, 1),
        "block_params_M": round(block_params(model) / 1e6, 1),
        "block_nonzero_M": round(block_params(model, nonzero=True) / 1e6, 1),
        "live_layers": len(live_layers(model)),
    }


@torch.no_grad()
def latency(model, prompt_len=512, gen_len=128, batch=1, warmup=1, reps=3):
    """Prefill time (s) for `prompt_len` tokens, decode throughput (tokens/s) for `gen_len` greedy tokens, and peak memory."""
    device = model_device(model)
    x = torch.randint(100, 1000, (batch, prompt_len), device=device)
    kw = dict(do_sample=False, pad_token_id=0, eos_token_id=None)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        model.generate(x, max_new_tokens=gen_len, min_new_tokens=gen_len, **kw)
    prefill, total = [], []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        model(input_ids=x, use_cache=False)
        torch.cuda.synchronize(); t1 = time.perf_counter()
        model.generate(x, max_new_tokens=gen_len, min_new_tokens=gen_len, **kw)
        torch.cuda.synchronize(); t2 = time.perf_counter()
        prefill.append(t1 - t0)
        total.append(t2 - t1)
    p, t = min(prefill), min(total)
    return {"prefill_s": round(p, 4), "decode_tok_s": round(batch * gen_len / max(t - p, 1e-6), 1),
            "peak_mem_GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
