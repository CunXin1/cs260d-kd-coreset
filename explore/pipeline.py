"""Shared by run.py (prune + evaluate) and recover.py (prune + LoRA distillation + evaluate)."""
import json
import time

from kdcore.pruning import depth as depth_mod
from kdcore.pruning import width as width_mod
from kdcore.pruning.calibration import load_calibration
from lib import (OUT, calib_from_pool, chat_pool, eval_mc, eval_mc_flat, fidelity, free_memory, gen_eval, gen_items,
                 kept, load, log, model_device)
from prune_lib import _runs, compress_sequential, depth_replace, hybrid_keep, param_count, width_sequential


def add_prune_args(p):
    p.add_argument("--method", choices=["width", "depth", "hybrid", "none"], default="width")
    p.add_argument("--target", type=float, default=0.2, help="fraction of decoder-block parameters removed")
    p.add_argument("--engine", choices=["oneshot", "seq"], default="seq", help="oneshot = the team's width.prune")
    p.add_argument("--select", default="wanda", choices=["wanda", "obs"])
    p.add_argument("--recon", default="lsp", choices=["none", "bias", "ls", "lsp", "lsg", "obs"])
    p.add_argument("--lam", type=float, default=1.0, help="lsp/lsg: shrinkage toward the FLAP weights")
    p.add_argument("--damp", type=float, default=0.01, help="OBS / plain-LS damping")
    p.add_argument("--rdamp", type=float, default=1.0, help="ridge of the linear layer replacements")
    p.add_argument("--calib", default="chat", choices=["chat", "c4", "team"],
                   help="chat: our 280-record pool; team: kdcore get_calibration('chat') = the damage map's data; c4")
    p.add_argument("--n_calib", type=int, default=64)
    p.add_argument("--calib_seed", type=int, default=0, help="order of chat-pool records before packing")
    p.add_argument("--calib_records", default=None, help="JSON list of chat-pool record ids to calibrate on")
    p.add_argument("--replace", default="none", choices=["none", "linear"])
    p.add_argument("--fit", default="local", choices=["local", "global"], help="depth replacement target")
    p.add_argument("--layers", default=None, help="depth: comma-separated layers to remove (default: greedy)")
    p.add_argument("--keep_counts", default=None, help="width: JSON file {layer: channels kept}")
    p.add_argument("--n_layers", type=int, default=3, help="hybrid: layers removed (greedy order), rest by width")
    p.add_argument("--correct", action="store_true", help="depth: lsg-correct the remaining MLPs (no channels removed)")
    p.add_argument("--sel_target", type=float, default=0.2, help="target of the cached greedy layer selection")


def calibration(args, tok, model=None):
    if args.calib == "c4":
        return load_calibration(tok, "c4", n=args.n_calib)
    if args.calib == "team":  # exactly the calibration of the damage map (cached in checkpoints/calib/)
        from kdcore.pruning.calibration import get_calibration
        if model_device(model).type == "mps":
            _mps_generate_patch()
        return get_calibration(model, tok, "chat", n=args.n_calib)
    pool = chat_pool()
    if args.calib_records:
        ids = json.loads(open(args.calib_records).read())
        by = {r["id"]: r for r in pool}
        return calib_from_pool(pool, n=args.n_calib, records=[by[i] for i in ids])
    return calib_from_pool(pool, n=args.n_calib, seed=args.calib_seed)


def _mps_generate_patch():
    """kdcore's chat_calibration sizes generation batches from CUDA memory; on MPS use batches of 8 and release
    the allocator cache after each, otherwise memory grows past 12GB. Same prompts, same greedy answers."""
    import kdcore.eval.runner as runner
    if getattr(runner, "_mps_patched", False):
        return
    orig = runner.generate

    def generate(model, tok, prompts, max_new_tokens, batch_size=None, stop=None):
        out = []
        for b in range(0, len(prompts), 8):
            out += orig(model, tok, prompts[b:b + 8], max_new_tokens, batch_size=8, stop=stop)
            free_memory()
        return out
    runner.generate = generate
    runner._mps_patched = True


def prune_model(model, tok, args):
    """Prune in place (depth may reload the dense model after choosing layers). Returns (model, tok, info)."""
    info = {}
    if args.method == "none":
        return model, tok, info
    calib = calibration(args, tok, model)
    if args.method == "width":
        if args.engine == "oneshot":
            width_mod.prune(model, calib, target=args.target, compensate=(args.recon == "bias"))
        else:
            kc = None
            if args.keep_counts:
                kc = {int(k): v for k, v in json.loads(open(args.keep_counts).read()).items()}
            info["kept_channels"] = width_sequential(model, calib, target=args.target, select=args.select,
                                                     recon=args.recon, damp=args.damp, keep_counts=kc,
                                                     lam=args.lam)
    else:
        if args.layers:
            removed = [int(x) for x in args.layers.split(",")]
        else:
            sel = OUT / f"depth_select_{args.calib}{args.n_calib}_t{args.sel_target}.json"
            if not sel.exists():
                r = depth_mod.prune(model, calib, target=args.sel_target)
                sel.write_text(json.dumps({k: r[k] for k in ("removed_layers", "removal_order", "loss_trace")}))
                del model
                free_memory()
                model, tok = load()  # depth.prune applied the removal; start again from the dense weights
            s = json.loads(sel.read_text())
            removed = sorted(s["removal_order"][:args.n_layers]) if args.method == "hybrid" else s["removed_layers"]
        info["removed_layers"] = removed
        if args.method == "hybrid" or args.correct:
            kc = None
            if args.method == "hybrid":
                kc = hybrid_keep(model, removed, args.target, len(_runs(removed)) if args.replace == "linear" else 0)
                info["kept_channels"] = sorted(set(kc.values()))
            compress_sequential(model, calib, removed, kc, replace=args.replace, select=args.select, recon="lsg",
                                lam=args.lam, damp=args.damp, rdamp=args.rdamp)
        else:
            depth_replace(model, calib, removed, replace=args.replace, damp=args.rdamp, target=args.fit)
    free_memory()
    return model, tok, info


def team_dense_mc(items):
    """The damage map's dense per-item results (results/eval/<model>/dense.json), as the denominator of kept."""
    from lib import ROOT, SLUG
    d = json.loads((ROOT / "results" / "eval" / SLUG / "dense.json").read_text())["items"]
    return {it["id"]: bool(d[it["id"]].get("correct")) for it in items}


def evaluate(model, tok, ref, items, fdata, tag, gen=False, ref_team=False):
    """ref_team: score MC one item at a time (= runner.score_mc, as the damage map does) and compute kept against
    the damage map's dense results, so numbers line up with results/damage_map/scores.md."""
    t = time.time()
    if ref_team:
        row = {"mc": kept(eval_mc_flat(model, tok, items), team_dense_mc(items), items), "mc_ref": "damage map dense"}
    else:
        row = {"mc": kept(eval_mc(model, tok, items), ref["mc"], items)}
    row["fid"] = fidelity(model, fdata)
    m, f = row["mc"], row["fid"]["mean"]
    log(f"[{tag}] MC mean kept {m['mean_kept']:.3f} (knowledge {m['knowledge']['kept']:.2f}, reasoning "
        f"{m['reasoning']['kept']:.2f}, language {m['language']['kept']:.2f}) | fidelity KL {f['kl']:.3f} "
        f"agree {f['agree']:.3f} ({(time.time() - t) / 60:.1f} min)")
    if gen:
        t = time.time()
        gi = gen_items()
        row["gen"] = kept(gen_eval(model, tok, gi), ref["gen"], gi)
        g = row["gen"]
        log(f"[{tag}] generation mean kept {g['mean_kept']:.3f} (calculation {g['calculation']['kept']:.2f}, "
            f"math {g['math']['kept']:.2f}, code {g['code']['kept']:.2f}) ({(time.time() - t) / 60:.1f} min)")
    free_memory()
    return row


__all__ = ["add_prune_args", "calibration", "prune_model", "evaluate", "param_count"]
