"""Vision damage map (proposal §2.6, Yidian Chen): how much of a pruned VLM's ability to *see* survives?

Loads the dense multimodal checkpoint, re-applies one of the group's pruning recipes (language model only, exactly
as in the text damage map), and scores three vision benchmarks on fixed random subsets:

    pope     object hallucination, yes / no         lmms-lab/POPE (test), equal numbers per category
    mmbench  general visual multiple choice, A-D    lmms-lab/MMBench (en, dev)
    textvqa  reading text in images, short answer   lmms-lab/textvqa (validation), VQA accuracy

POPE and MMBench are scored from the next-token logits of the answer options (one forward pass, no answer parsing);
TextVQA by greedy generation. A WikiText-2 perplexity check against results/pruning/ verifies that the dtype and the
re-applied recipe reproduce the group's pruned model.

    python scripts/vision_eval.py --n 20 --configs dense depth_0.2      # smoke test, a few minutes
    python scripts/vision_eval.py                                        # dense + the 7 GRID settings, 300 per task

Calibration (--calib) follows the group: "chat" (default since 2026-11-30: the dense model answers recovery-pool
prompts in its chat template; cached in checkpoints/calib/) or "c4" (the ablation, results/*_c4/).

Recipes, in order of preference:
  1. --recipes_dir with the .pt files written by prune_all.py (checkpoints/pruned/<model>/<tag>.pt);
  2. the JSON copies in results/pruning/<model>/ (results/pruning_c4/ for --calib c4): depth exactly; width with
     the kept channels from the JSON and the FLAP bias recomputed on the same calibration data;
  3. otherwise the pruning is re-run with the group's code and calibration (always the case for 2:4, whose masks
     are not in the JSON).
Output: results/vision/<model>/<tag>.json (results/vision_c4/ for --calib c4): scores, per-category scores, timing,
per-question records.
Existing outputs are skipped, so an interrupted run resumes.
"""
import argparse
import dataclasses
import gc
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kdcore.data import wikitext_test  # noqa: E402
from kdcore.evaluate import perplexity  # noqa: E402
from kdcore.pruning import bos_first, depth, load_model, semistructured, width  # noqa: E402
from kdcore.pruning.arch import live_layers, mlp_projections, model_device  # noqa: E402
from kdcore.pruning.calibration import get_calibration  # noqa: E402
from kdcore.pruning.recipe import DEFAULT_CALIB, GRID, apply_recipe, channels_from_b64, tag  # noqa: E402
from kdcore.pruning.stats import summary  # noqa: E402

TASKS = ("pope", "mmbench", "textvqa")
SHORT_ANSWER = "\nAnswer the question using a single word or phrase."
MC_ANSWER = "\nAnswer with the option's letter from the given choices directly."


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------- data
def _rgb(img):
    return img.convert("RGB")


def _text(v):
    """MMBench stores missing options / hints as None or the string 'nan'."""
    if v is None:
        return ""
    v = str(v).strip()
    return "" if v.lower() == "nan" else v


def load_items(n, seed=0):
    """Fixed random subsets: n questions per task (POPE: n // 3 per category)."""
    from datasets import load_dataset
    rng = random.Random(seed)
    items = []

    ds = load_dataset("lmms-lab/POPE", split="test")
    cats = sorted(set(ds["category"]))
    by_cat = {c: [i for i, x in enumerate(ds["category"]) if x == c] for c in cats}
    for c in cats:
        for i in sorted(rng.sample(by_cat[c], n // len(cats))):
            ex = ds[i]
            items.append({"task": "pope", "id": f"pope/{ex['question_id']}", "category": c, "image": _rgb(ex["image"]),
                          "prompt": ex["question"] + SHORT_ANSWER, "answer": ex["answer"].strip().lower()})

    ds = load_dataset("lmms-lab/MMBench", "en", split="dev")
    for i in sorted(rng.sample(range(len(ds)), min(n, len(ds)))):
        ex = ds[i]
        letters = [L for L in "ABCD" if _text(ex.get(L))]
        options = "\n".join(f"{L}. {_text(ex[L])}" for L in letters)
        hint = _text(ex.get("hint"))
        prompt = (hint + "\n" if hint else "") + _text(ex["question"]) + "\n" + options + MC_ANSWER
        items.append({"task": "mmbench", "id": f"mmbench/{ex['index']}",
                      "category": _text(ex.get("L2-category") or ex.get("l2-category") or ex.get("category")),
                      "image": _rgb(ex["image"]), "prompt": prompt, "answer": _text(ex["answer"]), "letters": letters})

    ds = load_dataset("lmms-lab/textvqa", split="validation", streaming=True).shuffle(seed=seed, buffer_size=1000)
    for ex in ds.take(n):
        items.append({"task": "textvqa", "id": f"textvqa/{ex['question_id']}", "category": "all",
                      "image": _rgb(ex["image"]), "prompt": ex["question"] + SHORT_ANSWER, "answers": ex["answers"]})
    return items


# ------------------------------------------------------------------------------------------------- scoring
ARTICLES = {"a", "an", "the"}
NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
           "seven": "7", "eight": "8", "nine": "9", "ten": "10"}


def vqa_normalize(s):
    s = s.lower().replace("\n", " ").replace("\t", " ").strip()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)          # 1,000 -> 1000
    s = re.sub(r"[^\w\s.]|(?<!\d)\.(?!\d)", " ", s)  # drop punctuation, keep decimal points
    words = [NUMBERS.get(w, w) for w in s.split() if w not in ARTICLES]
    return " ".join(words)


def vqa_accuracy(pred, answers):
    """Standard VQA accuracy, min(1, #annotators who gave this answer / 3)."""
    p = vqa_normalize(pred)
    return min(1.0, sum(vqa_normalize(a) == p for a in answers) / 3)


def first_token_ids(tok, words):
    ids = set()
    for w in words:
        t = tok.encode(w, add_special_tokens=False)
        if t:
            ids.add(t[0])
    return ids


def option_ids(tok, classes):
    """{class: token ids that start it}, dropping ids shared between classes (e.g. a bare leading space)."""
    raw = {c: first_token_ids(tok, words) for c, words in classes.items()}
    shared = {i for c in raw for i in raw[c] if any(i in raw[d] for d in raw if d != c)}
    return {c: sorted(ids - shared) for c, ids in raw.items()}


def cap_image_size(processor, n):
    """Limit the longest image edge (Pixtral-style processors resize to fit `longest_edge`)."""
    ip = getattr(processor, "image_processor", None)
    size = getattr(ip, "size", None)
    if isinstance(size, dict) and "longest_edge" in size:
        ip.size = {**size, "longest_edge": n}
    elif getattr(size, "longest_edge", None):
        ip.size = dataclasses.replace(size, longest_edge=n)


def encode(processor, image, prompt, device, dtype):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    return {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device)) for k, v in inputs.items()
            if torch.is_tensor(v)}


@torch.no_grad()
def score_item(model, processor, tok, it, ids, dtype, max_new_tokens):
    device = model_device(model)
    inputs = encode(processor, it["image"], it["prompt"], device, dtype)
    if it["task"] == "textvqa":
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        pred = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
        return {"pred": pred, "score": vqa_accuracy(pred, it["answers"]), "format_ok": bool(pred)}
    logits = model(**inputs, use_cache=False).logits[0, -1].float()
    classes = ids["pope"] if it["task"] == "pope" else {L: ids["mmbench"][L] for L in it["letters"]}
    best = {c: logits[v].max().item() if v else float("-inf") for c, v in classes.items()}
    pred = max(best, key=best.get)
    top = int(logits.argmax())
    return {"pred": pred, "score": float(pred == it["answer"]),
            "format_ok": any(top in v for v in classes.values())}  # would greedy decoding even answer in format?


# ------------------------------------------------------------------------------------------------- recipes
def suffix(calib):
    return "" if calib == DEFAULT_CALIB else f"_{calib}"


def pruning_json(name, cfg, calib):
    p = ROOT / "results" / f"pruning{suffix(calib)}" / name.replace("/", "__") / f"{cfg}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def apply_config(model, tok, name, cfg, args, calib_cache):
    """Prune `model` in place like the group's recipe `cfg` (e.g. width_0.2, depth_0.1, 24). Returns the source used."""
    if cfg == "dense":
        return "dense"
    if args.recipes_dir and (Path(args.recipes_dir) / f"{cfg}.pt").exists():
        apply_recipe(model, torch.load(Path(args.recipes_dir) / f"{cfg}.pt", weights_only=False))
        return "pt"
    method, target = next((m, t) for m, t in GRID if tag(m, t) == cfg)
    js = pruning_json(name, cfg, args.calib)

    def calib():  # always called while the model is still dense (chat calibration needs the dense model)
        n = (js or {}).get("n_calib", 64)
        if n not in calib_cache:
            calib_cache[n] = get_calibration(model, tok, source=args.calib, n=n)
        return calib_cache[n]

    if method == "depth" and js and "removed_layers" in js:
        depth.apply(model, js["removed_layers"])
        return "json"
    if method == "width" and js and "kept_channels" in js:
        kept = {int(i): channels_from_b64(v["bits"], v["n_dense"]) for i, v in js["kept_channels"].items()}
        _, means = width.channel_stats(model, calib())  # FLAP bias, as in width.prune (not stored in the JSON)
        bias = {}
        for i, layer in live_layers(model):
            W = mlp_projections(layer)[2].weight
            removed = torch.ones(W.shape[1], dtype=torch.bool, device=W.device)
            removed[kept[i].to(W.device)] = False
            bias[i] = (W[:, removed].float() @ means[i].to(W.device)[removed]).cpu()
        width.apply(model, kept, bias)
        return "json+bias"
    if method == "width":
        width.prune(model, calib(), target=target)
    elif method == "depth":
        depth.prune(model, calib(), target=target)
    else:
        semistructured.prune(model, calib(), n=2, m=4)
    return "re-pruned"


# ------------------------------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Ministral-3-3B-Instruct-2512-BF16")
    p.add_argument("--configs", nargs="+", default=["dense"] + [tag(m, t) for m, t in GRID])
    p.add_argument("--n", type=int, default=300, help="questions per task")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
                   help="auto: bfloat16 if the GPU supports it, else float16 (e.g. Kaggle T4)")
    p.add_argument("--device", default="cuda", help='"cuda", or "auto" to split across GPUs (e.g. float32 on 2x T4)')
    p.add_argument("--max_image_size", type=int, default=1024, help="longest image edge in pixels")
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--recipes_dir", default=None, help="folder with prune_all.py recipes (<tag>.pt)")
    p.add_argument("--wiki_segments", type=int, default=8, help="same as prune_all.py; 0 skips the check")
    p.add_argument("--calib", default=DEFAULT_CALIB, choices=["chat", "c4"], help="calibration used for pruning")
    p.add_argument("--out_dir", default=None, help="default: results/vision (results/vision_c4 for --calib c4)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    if args.dtype == "auto":
        try:
            bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # older torch has no including_emulation
            bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        args.dtype = "bfloat16" if bf16 else "float16"
    dtype = getattr(torch, args.dtype)
    out_dir = Path(args.out_dir or ROOT / "results" / f"vision{suffix(args.calib)}") / args.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for c in args.configs if args.overwrite or not (out_dir / f"{c}.json").exists()]
    log(f"model {args.model} | {args.dtype} on {args.device} | calib {args.calib} | {args.n} per task | to do: {todo}")
    if not todo:
        return

    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model)
    cap_image_size(processor, args.max_image_size)

    t0 = time.time()
    items = [it for it in load_items(args.n) if it["task"] in args.tasks]
    log(f"loaded {len(items)} questions ({time.time() - t0:.0f}s)")
    calib_cache, wiki = {}, None

    for cfg in todo:
        t0 = time.time()
        model, tok = load_model(args.model, dtype=dtype, device=args.device)
        processor.tokenizer = tok  # the group's tokenizer (Mistral regex fix); same vocabulary
        source = apply_config(model, tok, args.model, cfg, args, calib_cache)
        row = {"model": args.model, "config": cfg, "calib": args.calib, "recipe_source": source, "dtype": args.dtype,
               "n_per_task": args.n, "max_image_size": args.max_image_size, **summary(model)}
        if args.wiki_segments:
            if wiki is None:
                wiki = bos_first(wikitext_test(tok, args.wiki_segments), tok)
            row["ppl_wikitext"] = round(perplexity(model, wiki, model_device(model)), 3)
            ref = (pruning_json(args.model, cfg, args.calib) or {}).get("ppl_wikitext")
            if ref:
                row["ppl_wikitext_ref"] = ref
                if abs(row["ppl_wikitext"] / ref - 1) > 0.05:
                    log(f"  WARNING: perplexity {row['ppl_wikitext']} vs the group's {ref}: the dtype or the "
                        f"re-applied recipe does not reproduce their model")
        log(f"[{cfg}] recipe from {source}, live layers {row['live_layers']}, "
            f"block params {row['block_params_M']}M, ppl {row.get('ppl_wikitext')} (ref {row.get('ppl_wikitext_ref')})")

        ids = {"pope": option_ids(tok, {"yes": ["Yes", "yes", " Yes", " yes", "YES"],
                                        "no": ["No", "no", " No", " no", "NO"]}),
               "mmbench": option_ids(tok, {L: [L, " " + L] for L in "ABCD"})}
        records, t_task = [], {}
        for k, it in enumerate(items):
            t = time.time()
            r = score_item(model, processor, tok, it, ids, dtype, args.max_new_tokens)
            t_task[it["task"]] = t_task.get(it["task"], 0.0) + time.time() - t
            records.append({"id": it["id"], "task": it["task"], "category": it["category"], **r})
            if (k + 1) % 50 == 0:
                log(f"  {k + 1}/{len(items)} ({(time.time() - t0) / 60:.1f} min)")

        scores = {}
        for task in args.tasks:
            rs = [r for r in records if r["task"] == task]
            cats = sorted({r["category"] for r in rs})
            scores[task] = {"acc": round(sum(r["score"] for r in rs) / len(rs), 4), "n": len(rs),
                            "format_ok": round(sum(r["format_ok"] for r in rs) / len(rs), 4),
                            "s_per_item": round(t_task[task] / len(rs), 3),
                            "by_category": {c: round(sum(r["score"] for r in rs if r["category"] == c) /
                                                     sum(r["category"] == c for r in rs), 4) for c in cats}}
        row.update(scores=scores, minutes=round((time.time() - t0) / 60, 1), items=records)
        (out_dir / f"{cfg}.json").write_text(json.dumps(row, indent=1, ensure_ascii=False), encoding="utf-8")
        log(f"[{cfg}] " + "  ".join(f"{t} {s['acc']:.3f}" for t, s in scores.items()) + f"  ({row['minutes']} min)")
        del model
        gc.collect()
        torch.cuda.empty_cache()
    log(f"done; results in {out_dir}")


if __name__ == "__main__":
    main()
