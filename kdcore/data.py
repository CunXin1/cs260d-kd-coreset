"""Data: a C4 candidate pool, a disjoint C4 calibration set, a C4 held-out set, and WikiText-2 test."""
import gzip
import json

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download

C4_FILE = "en/c4-validation.00000-of-00008.json.gz"  # ~40MB, ~45k documents


def c4_tokens(tok, first_doc, last_doc):
    """Tokenize C4 documents [first_doc, last_doc) and concatenate them (each starts with </s>)."""
    path = hf_hub_download("allenai/c4", C4_FILE, repo_type="dataset")
    texts = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= last_doc:
                break
            if i >= first_doc:
                texts.append(json.loads(line)["text"])
    ids = tok(texts).input_ids
    return torch.tensor([t for doc in ids for t in doc])


def chunk(stream, length, n=None):
    m = stream.numel() // length
    if n is not None:
        m = min(m, n)
    return stream[: m * length].view(m, length)


def load_c4_splits(tok, pool_size=2000, seq_len=512, n_calib=16, n_heldout=20):
    """pool: (pool_size, seq_len) candidates for recovery training.
    calib: (n_calib, seq_len) disjoint chunks used only to score channels for pruning.
    heldout: (n_heldout, 2048) chunks from far-away documents, for evaluation."""
    stream = c4_tokens(tok, 0, 6000)
    chunks = chunk(stream, seq_len)
    assert chunks.shape[0] >= pool_size + n_calib, chunks.shape
    pool = chunks[:pool_size]
    calib = chunks[pool_size:pool_size + n_calib]
    heldout = chunk(c4_tokens(tok, 30000, 31000), 2048, n_heldout)
    return pool, calib, heldout


def wikitext_test(tok, n_segments=None, length=2048):
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(wt["text"]), return_tensors="pt").input_ids[0]
    return chunk(ids, length, n_segments)


def wikitext_train_chunks(tok, n, length, seed):
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n\n".join(wt["text"]), return_tensors="pt").input_ids[0]
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, ids.numel() - length - 1, (n,), generator=g).tolist()
    return torch.stack([ids[s:s + length] for s in starts])
