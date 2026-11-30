# Which Data Heals a Pruned Model?

CS 260D (Large-Scale Machine Learning, Fall 2026) course project.

We structurally prune a small language model, which really makes it smaller and faster, and then recover its quality by **knowledge distillation (KD)** from the original model. The research question is **which data to distill on** when the data budget is small.

We adapt CRAIG (gradient coresets, Lecture 8) to the KD loss. The per-token gradient of `KL(p_teacher || p_student)` with respect to the student's logits is `p_s − p_t`, the analogue of CRAIG's `p − y`. We pick a weighted subset of the data whose gradients represent the whole pool, using facility location and greedy selection.

See [proposal.md](proposal.md) for motivation, related work, preliminary results and the plan. [summary_onepage.md](summary_onepage.md) is the one-page version for the Nov 30 Bruinlearn submission.

**Preliminary results** ([results/prelim.json](results/prelim.json)). OPT-125M with 50% of MLP channels removed; 128 of 2,000 C4 chunks; 150 KD steps.

| Recovery data | WikiText-2 ppl | C4 ppl |
|---|---|---|
| no recovery | 89.8 | 66.0 |
| random (2 seeds) | 63.6 – 65.5 | 43.0 – 43.4 |
| highest KL (2 seeds) | **54.0 – 54.3** | 43.6 – 43.8 |
| damage-weighted coverage (2 seeds, [results/damage_fl.json](results/damage_fl.json)) | 55.0 – 55.3 | 43.5 |
| CRAIG-KD, weighted | 67.4 | 48.4 |
| CRAIG-KD, unweighted | 58.4 | 43.5 |
| whole pool (reference) | 51.4 | 40.8 |

## Layout

```
kdcore/
  data.py        C4 candidate pool / calibration / held-out splits, WikiText-2 test
  prune.py       structured pruning of OPT MLP channels (Wanda-sp style score, removes channels)
  features.py    per-sequence KD-gradient proxy g = W_lm^T (p_s - p_t), KL, and embedding features
  select.py      random, highest-KL, embedding k-means, CRAIG facility location (+ weights), gradient error
  distill.py     KD recovery loop with optional per-sequence weights
  sparsegpt.py   one-shot SparseGPT (with optional weighted Hessian) and magnitude-pruning baselines
  evaluate.py    perplexity
scripts/
  run_prelim.py          main experiment: prune -> select recovery data -> distill -> evaluate
  oneshot_calibration.py one-shot (no training) pruning: magnitude vs SparseGPT, calibration size
results/
  prelim.json, prelim.log  preliminary results
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu132   # CUDA machines
pip install -r requirements.txt
```

Notes for Apple Silicon:
- On **macOS 14**, torch ≥ 2.15 crashes on MPS matrix multiplication. Use torch 2.11 or upgrade to macOS 15. Check with `python -c "import torch; a=torch.randn(4,4,device='mps'); print(a@a.T)"`.
- Everything runs on a 16GB MacBook Air M3. KD recovery takes about 2.3 s/step (batch 4 × 512 tokens) and peaks around 9GB.
- Prevent sleep during long runs: `caffeinate -i python scripts/run_prelim.py ...`. Closing the lid still suspends the run.

On a CUDA machine or Colab, the same commands run unchanged; the device is picked automatically.

## Run

```bash
# Main preliminary experiment (~70 min on an M3): 7 selection methods, budget 128 of a 2000-chunk C4 pool
python scripts/run_prelim.py --out results/prelim.json

# Faster smoke test (~8 min)
python scripts/run_prelim.py --pool 40 --budget 8 --steps 4 --wiki_segments 2 --out /tmp/tiny.json

# Pick methods / budgets
python scripts/run_prelim.py --methods random_s0 craig_kd --budget 64 --out results/b64.json

# One-shot unstructured pruning baselines (full WikiText-2 test, ~2 min per eval)
python scripts/oneshot_calibration.py --method magnitude
python scripts/oneshot_calibration.py --method sparsegpt --nsamples 16 128
```

Pool features are cached in `results/cache/` (git-ignored), so re-runs with the same pool skip the feature pass.

Selection methods in `run_prelim.py`:

| name | what it picks | weights |
|---|---|---|
| `random_s{seed}` | uniform random subset | uniform |
| `high_kl` | the B sequences with the largest teacher–student KL ("most degraded first") | uniform |
| `kmeans_emb` | point nearest each k-means centroid in teacher-embedding space | uniform |
| `craig_kd` | facility location in KD-gradient space (**ours**) | cluster sizes |
| `craig_kd_unweighted` | same subset as `craig_kd` (ablation) | uniform |
| `damage_fl` | damage-weighted coverage: facility location with each pool point weighted by its KL | uniform |
| `full_pool` | no selection: stream through the whole pool (reference, uses more data) | uniform |

All methods use the same number of KD steps, so compute is equal and only the data differs. Append `:sN` to a method name to rerun it with training seed N, e.g. `--methods high_kl:s1 damage_fl:s1`.

## Team

| member | responsibility |
|---|---|
| _TBD_ | compression pipeline and evaluation |
| _TBD_ | selection algorithms (facility location, lazy greedy) |
| _TBD_ | theory: CRAIG bound for KD and gradient-error diagnostics |
| _TBD_ | baselines and ablations |
| _TBD_ | scaling to other models (Pythia / Qwen2.5-0.5B), chat demo, writing |
