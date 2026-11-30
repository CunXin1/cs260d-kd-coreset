"""The evaluation suite: 1000 fixed questions in 7 capability categories, each spanning easy to hard.

Every item carries a `difficulty` label (easy / medium / hard) taken from the dataset itself:

| category    | source                          | n   | difficulty label                                                  |
|-------------|---------------------------------|-----|-------------------------------------------------------------------|
| knowledge   | MMLU test                       | 210 | subject level: elementary/high-school, other, college/professional |
| reasoning   | ARC test (60 Easy, 100 Chall.)  | 160 | ARC-Easy vs. ARC-Challenge                                        |
| language    | HellaSwag val + Winogrande val  | 200 | dense-model agreement (scripts/relabel_difficulty.py): all right,  |
|             | (100 each)                      |     | >= 2/3 right, fewer. build_suite gives HellaSwag in-domain vs.     |
|             |                                 |     | zero-shot and Winogrande unlabeled, which do not separate.         |
| math        | GSM8K test                      | 100 | number of solution steps: <=2, 3-4, >=5                           |
| calculation | EleutherAI/arithmetic + seeded  | 150 | 1-2 digit add/sub; 2-digit mult, 5-digit add/sub; generated       |
|             | generated items                 |     | 3x2 / 3x3-digit multiplication and a*b+c (hard), 50 each tier     |
| code        | HumanEval + MBPP test           | 100 | reference-solution length tertile within each source             |
| instruction | IFEval                          | 80  | number of instructions: 1, 2, >=3                                 |

Multiple choice makes up 570 items but little of the evaluation time; generation (430 items) dominates it.

The suite is built once (scripts/build_eval_suite.py) and stored in data/eval_suite.jsonl, so every model and
pruning configuration answers exactly the same questions. Only test / validation splits are used; calibration and
recovery data come from train splits.

Item types and their fields:
    mc       pairs: [[context, continuation], ...], answer: index, norm: length-normalise log-likelihood
    number   prompt, answer (string number)        -- calculation, math
    code     prompt, program_suffix (tests), entry -- code
    ifeval   prompt, instruction_id_list, kwargs   -- instruction
"""
import json
import random
import re
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download

SUITE_PATH = Path(__file__).resolve().parents[2] / "data" / "eval_suite.jsonl"
LETTERS = "ABCDE"


def _pick(rng, items, n):
    items = list(items)
    rng.shuffle(items)
    assert len(items) >= n, (len(items), n)
    return items[:n]


def _round_robin(rng, groups, n):
    """n items spread evenly over groups (dict name -> list), so no single subject dominates."""
    pools = {k: _pick(rng, v, len(v)) for k, v in sorted(groups.items())}
    out, keys = [], list(pools)
    rng.shuffle(keys)
    while len(out) < n:
        for k in keys:
            if pools[k] and len(out) < n:
                out.append(pools[k].pop())
    return out


def _letter_mc(header, question, choices):
    body = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{header}{question.strip()}\n{body}\nAnswer:", [f" {LETTERS[i]}" for i in range(len(choices))]


def knowledge(rng):
    ds = load_dataset("cais/mmlu", "all", split="test")
    by_level = {"easy": {}, "medium": {}, "hard": {}}
    for i, s in enumerate(ds["subject"]):
        level = ("easy" if s.startswith(("elementary_", "high_school_")) else
                 "hard" if s.startswith(("college_", "professional_")) else "medium")
        by_level[level].setdefault(s, []).append(i)
    items = []
    for level, groups in by_level.items():
        for i in _round_robin(rng, groups, 70):
            r = ds[i]
            subject = r["subject"].replace("_", " ")
            ctx, conts = _letter_mc(f"The following is a multiple choice question about {subject}.\n\n",
                                    r["question"], r["choices"])
            items.append({"id": f"mmlu/{i}", "category": "knowledge", "source": f"mmlu/{r['subject']}",
                          "difficulty": level, "type": "mc", "pairs": [[ctx, c] for c in conts],
                          "answer": r["answer"], "norm": False})
    return items


def reasoning(rng):
    items = []
    for config, level, n in (("ARC-Easy", "easy", 60), ("ARC-Challenge", "hard", 100)):
        ds = load_dataset("allenai/ai2_arc", config, split="test")
        for i in _pick(rng, range(len(ds)), n):
            r = ds[i]
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            ctx, conts = _letter_mc("", "Question: " + r["question"], texts)
            items.append({"id": f"arc/{r['id']}", "category": "reasoning", "source": config.lower(),
                          "difficulty": level, "type": "mc", "pairs": [[ctx, c] for c in conts],
                          "answer": labels.index(r["answerKey"]), "norm": False})
    return items


def _hellaswag_clean(text):  # same preprocessing as lm-eval's hellaswag task
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def language(rng):
    items = []
    ds = load_dataset("Rowan/hellaswag", split="validation")
    for split_type, level in (("indomain", "easy"), ("zeroshot", "hard")):
        idx = [i for i, s in enumerate(ds["split_type"]) if s == split_type]
        for i in _pick(rng, idx, 50):
            r = ds[i]
            ctx = _hellaswag_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize())
            items.append({"id": f"hellaswag/{r['ind']}", "category": "language", "source": "hellaswag",
                          "difficulty": level, "type": "mc",
                          "pairs": [[ctx, " " + _hellaswag_clean(e)] for e in r["endings"]],
                          "answer": int(r["label"]), "norm": True})
    ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    for i in _pick(rng, range(len(ds)), 100):
        r = ds[i]
        cut = r["sentence"].index("_")
        cont = " " + r["sentence"][cut + 1:].strip()
        items.append({"id": f"winogrande/{i}", "category": "language", "source": "winogrande",
                      "difficulty": "unlabeled", "type": "mc",
                      "pairs": [[r["sentence"][:cut] + o, cont] for o in (r["option1"], r["option2"])],
                      "answer": int(r["answer"]) - 1, "norm": False})
    return items


def math(rng):
    ds = load_dataset("openai/gsm8k", "main", split="test")
    levels = {"easy": [], "medium": [], "hard": []}
    for i, a in enumerate(ds["answer"]):
        steps = len([l for l in a.split("####")[0].strip().split("\n") if l.strip()])
        levels["easy" if steps <= 2 else "medium" if steps <= 4 else "hard"].append(i)
    items = []
    for level, n in (("easy", 34), ("medium", 33), ("hard", 33)):
        for i in _pick(rng, levels[level], n):
            r = ds[i]
            items.append({"id": f"gsm8k/{i}", "category": "math", "source": "gsm8k", "difficulty": level,
                          "type": "number",
                          "prompt": r["question"].strip() + "\n\nSolve the problem step by step. "
                                    "End with a final line of the form '#### <number>'.",
                          "answer": r["answer"].split("####")[1].strip().replace(",", ""), "max_new_tokens": 512})
    return items


ARITHMETIC = {  # EleutherAI/arithmetic files, 50 items per tier
    "easy": ["single_digit_three_ops", "two_digit_addition", "two_digit_subtraction"],
    "medium": ["two_digit_multiplication", "five_digit_addition", "five_digit_subtraction"],
}
TIER = 50


HARD_ARITHMETIC = {  # kind -> number of items; generated, since even 5-digit addition is nearly solved
    "3dx2d_multiplication": 20, "two_step_expression": 20, "3dx3d_multiplication": 10,
}


def _hard_arithmetic(rng, counts=HARD_ARITHMETIC):
    """Multi-digit multiplication and two-step expressions, generated with a fixed seed. Dense instruct models
    solve about half: 3x2-digit products ~0.7, 3x3-digit ~0.2. (4x3-digit products and (a+b)*c-d with 3-digit
    operands, used in the first suite, were solved 5% and 0% of the time, which leaves no room to measure damage.)"""
    r = rng.randint
    kinds = {
        "3dx2d_multiplication": lambda: (f"What is {(a := r(100, 999))} times {(b := r(10, 99))}?", a * b),
        "two_step_expression": lambda: (f"What is {(a := r(10, 99))} * {(b := r(10, 99))} + {(c := r(100, 999))}?",
                                        a * b + c),
        "3dx3d_multiplication": lambda: (f"What is {(a := r(100, 999))} times {(b := r(100, 999))}?", a * b),
    }
    return [(kind, k, *kinds[kind]()) for kind, n in counts.items() for k in range(n)]


def calculation(rng):
    items = []
    for level, files in ARITHMETIC.items():
        for f in files:
            path = hf_hub_download("EleutherAI/arithmetic", f"data/{f}.jsonl", repo_type="dataset")
            rows = [json.loads(l) for l in open(path, encoding="utf-8")]
            n = TIER // len(files) + (f == files[0]) * (TIER % len(files))
            for i in _pick(rng, range(len(rows)), n):
                q = rows[i]["context"].strip().removeprefix("Q:").split("\n")[0].strip()
                items.append({"id": f"arithmetic/{f}/{i}", "category": "calculation", "source": f,
                              "difficulty": level, "type": "number",
                              "prompt": q + " Answer with just the number.",
                              "answer": rows[i]["completion"].strip(), "max_new_tokens": 32})
    for kind, k, q, ans in _hard_arithmetic(rng):
        items.append({"id": f"arithmetic/generated/{kind}/{k}", "category": "calculation", "source": kind,
                      "difficulty": "hard", "type": "number", "prompt": q + " Answer with just the number.",
                      "answer": str(ans), "max_new_tokens": 32})
    return items


def _tertiles(rng, rows, length, n):
    """n rows split evenly into easy / medium / hard by length() tertile."""
    order = sorted(range(len(rows)), key=lambda i: length(rows[i]))
    k = len(order) // 3
    bins = {"easy": order[:k], "medium": order[k:2 * k], "hard": order[2 * k:]}
    sizes = {"easy": n - 2 * (n // 3), "medium": n // 3, "hard": n // 3}
    return [(i, lvl) for lvl, idx in bins.items() for i in _pick(rng, idx, sizes[lvl])]


CODE_INSTRUCTION = "Return the complete function in a single ```python code block, with no explanation."


def _n_lines(code):
    return len([l for l in code.strip().split("\n") if l.strip()])


def code(rng):
    items = []
    he = load_dataset("openai/openai_humaneval", split="test")
    for i, level in _tertiles(rng, he, lambda r: _n_lines(r["canonical_solution"]), 50):
        r = he[i]
        items.append({"id": f"humaneval/{r['task_id']}", "category": "code", "source": "humaneval",
                      "difficulty": level, "type": "code",
                      "prompt": f"Complete the following Python function.\n\n```python\n{r['prompt']}```\n\n"
                                + CODE_INSTRUCTION,
                      "code_prefix": r["prompt"], "entry": r["entry_point"],
                      "program_suffix": r["test"] + f"\ncheck({r['entry_point']})\n", "max_new_tokens": 512})
    mb = load_dataset("google-research-datasets/mbpp", "full", split="test")
    for i, level in _tertiles(rng, mb, lambda r: _n_lines(r["code"]), 50):
        r = mb[i]
        entry = re.search(r"assert\s+(?:not\s+)?\(?\s*([A-Za-z_]\w*)\s*\(", r["test_list"][0]).group(1)
        items.append({"id": f"mbpp/{r['task_id']}", "category": "code", "source": "mbpp",
                      "difficulty": level, "type": "code",
                      "prompt": f"{r['text']}\nYour code should pass this test:\n{r['test_list'][0]}\n\n"
                                + CODE_INSTRUCTION,
                      "code_prefix": r["test_setup_code"], "entry": entry,
                      "program_suffix": "\n".join(r["test_list"]) + "\n", "max_new_tokens": 512})
    return items


def instruction(rng):
    ds = load_dataset("google/IFEval", split="train")
    levels = {"easy": [], "medium": [], "hard": []}
    for i, ids in enumerate(ds["instruction_id_list"]):
        levels["easy" if len(ids) == 1 else "medium" if len(ids) == 2 else "hard"].append(i)
    items = []
    for level, idx in levels.items():
        for i in _pick(rng, idx, {"easy": 27, "medium": 27, "hard": 26}[level]):
            r = ds[i]
            items.append({"id": f"ifeval/{r['key']}", "category": "instruction", "source": "ifeval",
                          "difficulty": level, "type": "ifeval", "prompt": r["prompt"],
                          "instruction_id_list": r["instruction_id_list"],
                          "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in r["kwargs"]],
                          "max_new_tokens": 768})
    return items


BUILDERS = [knowledge, reasoning, language, math, calculation, code, instruction]


def build_suite(seed=0):
    items = []
    for builder in BUILDERS:
        items += builder(random.Random(f"{seed}/{builder.__name__}"))
    return items


def save_suite(items, path=SUITE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def load_suite(path=SUITE_PATH, categories=None):
    with open(path, encoding="utf-8") as f:
        items = [json.loads(l) for l in f]
    return [it for it in items if categories is None or it["category"] in categories]
