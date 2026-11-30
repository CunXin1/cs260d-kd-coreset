"""Few-shot exemplars for models without a chat template (the reference base models).

Base models answer a bare question with a number first and an explanation after it, or with no final answer at
all, so zero-shot generation scores near 0 for them. As in lm-eval, they get k worked examples in a
"Question: ... / Answer: ..." format, and their output is cut at the next "Question:". Exemplars come from train
splits (GSM8K, MBPP) or from items outside the suite (arithmetic), so they never repeat a test question.
Instruct models are unaffected: they keep their chat template and zero-shot prompts.

IFEval has no few-shot form; its scores for base models are not meaningful.
"""
import json
import random
import re

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from .suite import ARITHMETIC, CODE_INSTRUCTION, SUITE_PATH, _hard_arithmetic

FEWSHOT_PATH = SUITE_PATH.parent / "fewshot.json"
STOP = "\nQuestion:"


def _gsm8k(rng, k):
    ds = load_dataset("openai/gsm8k", "main", split="train")
    out = []
    for i in rng.sample(range(len(ds)), k):
        r = ds[i]
        steps, ans = r["answer"].split("####")
        steps = re.sub(r"<<.*?>>", "", steps).strip()  # drop the calculator annotations
        out.append([r["question"].strip() + "\n\nSolve the problem step by step. "
                    "End with a final line of the form '#### <number>'.", f"{steps}\n#### {ans.strip()}"])
    return out


def _arithmetic(rng, k, used):
    out = {}
    for files in ARITHMETIC.values():
        for f in files:
            path = hf_hub_download("EleutherAI/arithmetic", f"data/{f}.jsonl", repo_type="dataset")
            rows = [json.loads(l) for l in open(path, encoding="utf-8")]
            free = [i for i in range(len(rows)) if f"arithmetic/{f}/{i}" not in used]
            out[f] = [[rows[i]["context"].strip().removeprefix("Q:").split("\n")[0].strip()
                       + " Answer with just the number.", rows[i]["completion"].strip()] for i in rng.sample(free, k)]
    by_kind = {}
    for kind, _, q, ans in _hard_arithmetic(random.Random(rng.random())):  # a different seed than the suite
        by_kind.setdefault(kind, []).append([q + " Answer with just the number.", str(ans)])
    out.update({kind: rows[:k] for kind, rows in by_kind.items()})
    return out


def _mbpp(rng, k):
    ds = load_dataset("google-research-datasets/mbpp", "full", split="train")
    return [[f"{ds[i]['text']}\nYour code should pass this test:\n{ds[i]['test_list'][0]}\n\n{CODE_INSTRUCTION}",
             f"```python\n{ds[i]['code'].strip()}\n```"] for i in rng.sample(range(len(ds)), k)]


def build_fewshot(seed=0, k=5, k_code=3):
    """{source: [[question, answer], ...]} for every generative source in the suite except IFEval."""
    rng = random.Random(f"{seed}/fewshot")
    used = {json.loads(l)["id"] for l in open(SUITE_PATH, encoding="utf-8")}
    code = _mbpp(rng, k_code)  # HumanEval has no train split; MBPP exemplars show the answer format
    return {"gsm8k": _gsm8k(rng, k), **_arithmetic(rng, k, used), "mbpp": code, "humaneval": code}


def load_fewshot():
    return json.loads(FEWSHOT_PATH.read_text(encoding="utf-8")) if FEWSHOT_PATH.exists() else {}


def fewshot_prompt(shots, question):
    return "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in shots) + f"Question: {question}\nAnswer:"
