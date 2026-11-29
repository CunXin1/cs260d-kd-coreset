# Which Data Heals a Pruned Model? Coreset Selection for Distillation-Based Recovery of Small LMs

CS 260D project summary · Team: _[names]_ · Code: `github.com/martinjingyu/cs260d-kd-coreset`

## 1. Problem and motivation
Unstructured sparsity rarely speeds up inference, because the matrices keep their shape (compression ratio ≠ speedup). **Structured pruning** removes whole channels or heads, so the model really shrinks, but quality drops sharply. On OPT-125M, removing 50% of MLP channels (125.2M → 96.9M parameters) raises WikiText-2 perplexity from 27.6 to 89.8. The standard fix is **knowledge-distillation (KD) recovery** from the original dense model (as in Minitron), usually on large random web corpora.

We ask: **with a small data budget, which examples should the pruned student distill on?** This is the course's data-selection-for-training problem (CRAIG / CREST / S2L) in a new setting. The teacher is free (it is the model we started from) and supplies soft targets, so there is **no label noise**.

## 2. Method: CRAIG for the distillation loss
For the per-token KD loss KL(p_t‖p_s), the gradient with respect to the student logits is **p_s − p_t**, the analogue of CRAIG's p − y. Back-propagating through the LM head gives a cheap proxy g_i = mean_tokens W_lmᵀ(p_s − p_t) ∈ ℝ^d, computed with one teacher+student forward pass over the candidate pool.

**CRAIG-KD** greedily maximizes the monotone submodular facility-location function F(S) = Σ_i max_{j∈S} (d_max − ‖g_i − g_j‖), which gives a (1−1/e) guarantee. Each selected sequence gets weight γ_j equal to its cluster size, so that Σ_{j∈S} γ_j g_j ≈ Σ_i g_i, the full-pool recovery gradient.

**Damage-weighted coverage** is a variant that weights each pool point by its teacher–student KL: F(S) = Σ_i KL_i · max_{j∈S} s_ij. It covers where the pruned model is broken rather than the data distribution as a whole.

## 3. Related work
- **Pruning + recovery.** LLM-Pruner (LoRA), Sheared-LLaMA and Minitron (prune + KD) recover on large random corpora and do not ask which data to use.
- **Recovery data selection.** PASER (ICLR 2026) clusters instructions semantically and favors the most-degraded capabilities, for SFT recovery of 7B models. We use label-free KD from the dense teacher, select in gradient space, and run a controlled small-scale comparison of "representative" vs. "most-degraded" selection.
- **Calibration data for one-shot compression.** Beware of Calibration Data (ICLR 2025), COLA (2025) and CoverCal (2026) select the samples used to estimate the layer Hessian for SparseGPT/GPTQ. These methods involve no training and use unweighted subsets.
- **Data selection for training.** CRAIG, CREST and S2L; we transfer CRAIG to the KD objective.

## 4. Preliminary experiments
**Setup** (one 16GB Apple M3 laptop, about 75 minutes in total):
- **Model and pruning.** OPT-125M; 50% of MLP channels removed per layer, scored on 16 C4 chunks.
- **Pool and budget.** 2,000 C4 chunks of 512 tokens; budget B = 128 (6.4%).
- **KD recovery.** 150 steps, batch 4, AdamW (lr 1e-4, cosine). Every method gets **identical compute**; only the data differs.
- **Evaluation.** Perplexity (↓) on WikiText-2 test (40×2048 tokens) and held-out C4 (20×2048).
- **Grad. error.** ‖Σ_i g_i − Σ_{j∈S} γ_j g_j‖ / ‖Σ_i g_i‖, the quantity CRAIG bounds.

| Recovery data (equal compute) | WikiText-2 | C4 | grad. error |
|---|---|---|---|
| Dense model / pruned, no recovery | 27.6 / 89.8 | 26.7 / 66.0 | – |
| Random 128 (2 seeds) | 63.6 – 65.5 | 43.0 – 43.4 | 0.16 |
| Embedding k-means 128 | 65.3 | 43.4 | 0.18 |
| Highest KL 128 ("most degraded first", 2 seeds) | **54.0 – 54.3** | 43.6 – 43.8 | 1.62 |
| Damage-weighted coverage 128 (new, 2 seeds) | 55.0 – 55.3 | 43.5 | 1.49 |
| **CRAIG-KD 128 (ours, weighted)** | 67.4 | 48.4 | 0.24 |
| CRAIG-KD subset, unweighted (ablation) | 58.4 | 43.5 | 0.83 |
| Reference: stream the whole pool (600 distinct) | 51.4 | 40.8 | 0 |

**What we learned:**
1. **Recovery data matters at fixed compute.** 128-sequence subsets span 54–67 WikiText perplexity, against about ±1 seed noise.
2. **"Most-degraded-first" works for KD on WikiText.** It comes within 2.7 points of streaming the whole pool while using 6.4% of the data, and the result is stable across training seeds (54.0 and 54.3, a spread of about 0.3 vs. about 2 for random). It gives no gain on in-distribution C4. Our hypothesis: in the course's noisy-label settings, "hard" often meant mislabeled; with a teacher as the label source, hard means genuinely damaged. Selection also appears to shift *which* distribution gets recovered.
3. **Weighted CRAIG-KD failed, and the ablation shows why.** The cluster-size weights are extreme (max 186 vs. mean 15.6), so a few sequences dominate the Adam updates. Our hypothesis is that the model overfits to them; we will test this. The *same subset without weights* is second best on WikiText (58.4). The facility-location subset is enriched in high-KL sequences (mean KL 1.36 vs. 1.0 for random), and those turn out to be useful.
4. **The CRAIG error bound does not track quality here.** Highest-KL has the largest error but the best WikiText score, so a static, mean-pooled proxy computed at the start of recovery is not sufficient.
5. **Damage-weighted coverage matches highest-KL but does not beat it.** Maximizing F(S) = Σ_i KL_i · max_{j∈S} s_ij (still monotone submodular) gives 55.0–55.3 on WikiText and 43.5 on C4, against 54.0–54.3 and 43.6–43.8 for highest-KL. Its subset shares 86 of 128 sequences with highest-KL. At this budget the damage signal carries the gain, and coverage adds little on top.

**Sanity check: data matters even without training.** One-shot 50% unstructured pruning of OPT-125M gives WikiText-2 perplexity 193.4 with data-free magnitude pruning, versus 34.6 / 34.2 with SparseGPT using 16 / 128 calibration sequences (dense: 27.7).

## 5. Plan until Dec 11
1. **When does coverage start to matter?** Sweep budgets B ∈ {32, 64, 128, 256, 512}. As B grows, the top-KL sequences should become redundant, and we expect damage-weighted coverage to overtake plain highest-KL. We will also test mixtures of random and damage-aware data, to see whether they recover C4 quality without losing the WikiText gain.
2. **Fix the weights.** Try tempered γ^α with α ∈ {0, ½, 1}, clipping, and weighted *sampling* instead of loss scaling; test whether CRAIG's step-size assumptions break under Adam.
3. **Dynamic coresets.** Re-select every k steps as the student recovers (CREST-style), since the KD gradients change during training.
4. **Robustness.** 3 seeds for every method; harder pruning (keep 25–35% of channels, plus attention heads); a domain analysis of why the WikiText and C4 results diverge.
5. **Generality and demo.** Pythia-160M and Qwen2.5-0.5B (LoRA KD), and zero-shot tasks with lm-eval. We will distill a pruned Qwen2.5-0.5B-Instruct and demo it running locally.
