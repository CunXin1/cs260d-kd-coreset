"""The recovery prompt pool: training prompts grouped by the same 7 capabilities as the evaluation suite.

The dense model answers these prompts offline (the "teacher" answers), and the pruned model is trained on them
with LoRA. Every prompt comes from a train split, or is generated, and none overlaps the evaluation suite:
prompts sharing a 13-word sequence with any suite item are dropped.

| capability  | sources (train splits)                                       |
|-------------|--------------------------------------------------------------|
| knowledge   | SciQ, MMLU auxiliary_train (RACE, law, science MC)           |
| reasoning   | ARC-Easy, ARC-Challenge, OpenBookQA                          |
| language    | HellaSwag, Winogrande                                        |
| math        | GSM8K                                                        |
| calculation | generated arithmetic, the 10 kinds of the suite, other seed  |
| code        | MBPP train/validation/prompt, python_code_instructions_18k   |
| instruction | Dolly-15k, Tulu-3 persona instruction following (IFEval-like) |

Each record: id, capability, source, prompt (the user message), gold (reference answer when the source has one,
used to drop wrong teacher answers), max_new_tokens (generation budget for the teacher).
"""
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

from ..eval.suite import CODE_INSTRUCTION as SUITE_CODE_INSTRUCTION
from ..eval.suite import LETTERS, SUITE_PATH, _hellaswag_clean, load_suite

POOL_PATH = Path(__file__).resolve().parents[2] / "data" / "recovery_pool.jsonl"
MC_INSTRUCTION = "Explain your reasoning briefly, then give the final answer on its own line as 'Answer: <letter>'."
MATH_INSTRUCTION = "Solve the problem step by step. End with a final line of the form '#### <number>'."
CALC_INSTRUCTION = "Show your working, then give the final answer on its own line as 'Answer: <number>'."
MAX_NEW = {"knowledge": 256, "reasoning": 256, "language": 256, "math": 512, "calculation": 256, "code": 512,
           "instruction": 768}


def _mc(question, choices, answer_idx, header=""):
    body = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{header}{question.strip()}\n{body}\n\n{MC_INSTRUCTION}", LETTERS[answer_idx]


def _rec(capability, source, key, prompt, gold=None):
    return {"id": f"{source}/{key}", "capability": capability, "source": source, "prompt": prompt, "gold": gold,
            "max_new_tokens": MAX_NEW[capability]}


def knowledge(rng, n):
    out = []
    ds = load_dataset("allenai/sciq", split="train")
    for i in rng.sample(range(len(ds)), n // 2):
        r = ds[i]
        choices = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
        rng.shuffle(choices)
        out.append(_rec("knowledge", "sciq", i, *_mc(r["question"], choices, choices.index(r["correct_answer"]))))
    ds = load_dataset("cais/mmlu", "auxiliary_train", split="train")
    for i in rng.sample(range(len(ds)), n - n // 2):
        r = ds[i]["train"]
        if len(r["question"]) < 3000:  # skip the longest RACE passages
            out.append(_rec("knowledge", "mmlu_aux", i, *_mc(r["question"], r["choices"], r["answer"])))
    return out


def reasoning(rng, n):
    out = []
    for config in ("ARC-Easy", "ARC-Challenge"):
        ds = load_dataset("allenai/ai2_arc", config, split="train")
        for i, r in enumerate(ds):
            labels = r["choices"]["label"]
            if r["answerKey"] in labels:
                out.append(_rec("reasoning", config.lower(), i, *_mc("Question: " + r["question"], r["choices"]["text"],
                                                                     labels.index(r["answerKey"]))))
    ds = load_dataset("allenai/openbookqa", "main", split="train")
    for i, r in enumerate(ds):
        out.append(_rec("reasoning", "openbookqa", i, *_mc("Question: " + r["question_stem"], r["choices"]["text"],
                                                           r["choices"]["label"].index(r["answerKey"]))))
    return rng.sample(out, min(n, len(out)))


def language(rng, n):
    out = []
    ds = load_dataset("Rowan/hellaswag", split="train")
    for i in rng.sample(range(len(ds)), n // 2):
        r = ds[i]
        ctx = _hellaswag_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize())
        out.append(_rec("language", "hellaswag", i, *_mc(
            ctx, [_hellaswag_clean(e) for e in r["endings"]], int(r["label"]),
            header="Which ending continues the passage most naturally?\n\n")))
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="train")
    for i in rng.sample(range(len(ds)), n - n // 2):
        r = ds[i]
        out.append(_rec("language", "winogrande", i, *_mc(
            r["sentence"], [r["option1"], r["option2"]], int(r["answer"]) - 1,
            header="Which option correctly fills the blank (_)?\n\n")))
    return out


def math(rng, n):
    ds = load_dataset("openai/gsm8k", "main", split="train")
    return [_rec("math", "gsm8k", i, ds[i]["question"].strip() + "\n\n" + MATH_INSTRUCTION,
                 ds[i]["answer"].split("####")[1].strip().replace(",", ""))
            for i in rng.sample(range(len(ds)), min(n, len(ds)))]


ARITH_KINDS = {  # (question, answer) generators covering the suite's 10 arithmetic kinds
    "single_digit_three_ops": lambda r: (f"What is ({(a := r(1, 9))} {(o1 := '+-*'[r(0, 2)])} {(b := r(1, 9))}) "
                                         f"{(o2 := '+-*'[r(0, 2)])} {(c := r(1, 9))}?", eval(f"({a}{o1}{b}){o2}{c}")),
    "two_digit_addition": lambda r: (f"What is {(a := r(10, 99))} plus {(b := r(10, 99))}?", a + b),
    "two_digit_subtraction": lambda r: (f"What is {(a := r(10, 99))} minus {(b := r(10, 99))}?", a - b),
    "two_digit_multiplication": lambda r: (f"What is {(a := r(10, 99))} times {(b := r(10, 99))}?", a * b),
    "five_digit_addition": lambda r: (f"What is {(a := r(10000, 99999))} plus {(b := r(10000, 99999))}?", a + b),
    "five_digit_subtraction": lambda r: (f"What is {(a := r(10000, 99999))} minus {(b := r(10000, 99999))}?", a - b),
    "3dx2d_multiplication": lambda r: (f"What is {(a := r(100, 999))} times {(b := r(10, 99))}?", a * b),
    "3dx3d_multiplication": lambda r: (f"What is {(a := r(100, 999))} times {(b := r(100, 999))}?", a * b),
    "4dx3d_multiplication": lambda r: (f"What is {(a := r(1000, 9999))} times {(b := r(100, 999))}?", a * b),
    "mixed_expression": lambda r: (f"What is ({(a := r(100, 999))} + {(b := r(100, 999))}) * {(c := r(10, 99))} - "
                                   f"{(d := r(100, 999))}?", (a + b) * c - d),
}


def calculation(rng, n):
    seen = {it["prompt"].removesuffix(" Answer with just the number.") for it in load_suite(categories=["calculation"])}
    out = []
    for k in range(n):
        kind = list(ARITH_KINDS)[k % len(ARITH_KINDS)]
        q, ans = ARITH_KINDS[kind](rng.randint)
        if q not in seen:
            seen.add(q)
            out.append(_rec("calculation", kind, k, f"{q} {CALC_INSTRUCTION}", str(ans)))
    return out


CODE_INSTRUCTION = "Write the solution in a single ```python code block."


def code(rng, n):
    out = []
    for split in ("train", "validation", "prompt"):
        ds = load_dataset("google-research-datasets/mbpp", "full", split=split)
        out += [_rec("code", f"mbpp_{split}", r["task_id"], f"{r['text']}\nYour code should pass this test:\n"
                     f"{r['test_list'][0]}\n\n{CODE_INSTRUCTION}") for r in ds]
    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    for i in rng.sample(range(len(ds)), max(0, n - len(out))):
        r = ds[i]
        task = r["instruction"].strip() + (f"\n\nInput: {r['input'].strip()}" if r["input"].strip() else "")
        out.append(_rec("code", "python_18k", i, f"{task}\n\n{CODE_INSTRUCTION}"))
    return out[:n]


def instruction(rng, n):
    out = []
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    for i in rng.sample(range(len(ds)), n // 2):
        r = ds[i]
        ctx = r["context"].strip()
        out.append(_rec("instruction", "dolly", i, r["instruction"].strip() + (f"\n\n{ctx}" if ctx else "")))
    ds = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
    for i in rng.sample(range(len(ds)), n - n // 2):
        out.append(_rec("instruction", "tulu3_if", i, ds[i]["prompt"].strip()))
    return out


BUILDERS = [knowledge, reasoning, language, math, calculation, code, instruction]


TEMPLATES = [MATH_INSTRUCTION, MC_INSTRUCTION, CALC_INSTRUCTION, CODE_INSTRUCTION, SUITE_CODE_INSTRUCTION,
             "Answer with just the number."]


def _ngrams(text, n=13):
    """Word 13-grams of the question itself; the fixed answer-format instructions are shared with the suite on purpose."""
    for t in TEMPLATES:
        text = text.replace(t, " ")
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def _suite_ngrams():
    grams = set()
    for it in load_suite(SUITE_PATH):
        texts = [it["prompt"]] if "prompt" in it else [c + a for c, a in it["pairs"]]
        for t in texts:
            grams |= _ngrams(t)
    return grams


def build_pool(n_per_capability=8000, seed=0):
    """Returns (records, n_dropped_for_overlap). Deterministic for a given seed."""
    suite = _suite_ngrams()
    records, seen, dropped = [], set(), 0
    for builder in BUILDERS:
        for rec in builder(random.Random(f"{seed}/{builder.__name__}"), n_per_capability):
            if rec["prompt"] in seen:
                continue
            if _ngrams(rec["prompt"]) & suite:
                dropped += 1
                continue
            seen.add(rec["prompt"])
            records.append(rec)
    return records, dropped


def save_pool(records, path=POOL_PATH):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_pool(path=POOL_PATH, capabilities=None):
    with open(path, encoding="utf-8") as f:
        records = [json.loads(l) for l in f]
    return [r for r in records if capabilities is None or r["capability"] in capabilities]
