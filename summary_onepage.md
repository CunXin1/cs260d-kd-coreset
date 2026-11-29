**Which Data Heals a Pruned Model? Coreset Selection for Distillation-Based Recovery of Small LMs**
CS 260D · Team: _[names]_

**Idea and motivation.** Structured pruning removes whole channels or heads, so models really get smaller and faster, unlike unstructured sparsity, where compression ratio ≠ speedup. The cost is a large quality drop: on OPT-125M, removing 50% of MLP channels takes WikiText-2 perplexity from 27.6 to 89.8. The standard remedy is knowledge-distillation (KD) recovery from the dense model on large random corpora (Minitron). We ask **which data the pruned student should distill on under a small budget**, i.e. data selection for training (CRAIG / CREST / S2L) in a setting where the teacher provides soft targets and there is no label noise. Our method, **CRAIG-KD**, uses the fact that the KD gradient with respect to the student logits is p_s − p_t, the analogue of CRAIG's p − y. We embed each candidate by g = mean_tokens W_lmᵀ(p_s − p_t), greedily maximize the submodular facility-location function over these gradients, and weight each pick by its cluster size, so that the weighted subset approximates the full-pool recovery gradient.

**Related work.** LLM-Pruner, Sheared-LLaMA and Minitron recover pruned models on random data. PASER (ICLR 2026) selects SFT recovery data for 7B models via semantic clustering and "most-degraded-first" allocation; we use label-free KD, select in gradient space, and compare representative vs. most-degraded selection in a controlled setting. Calibration-set selection for one-shot SparseGPT/GPTQ (Beware of Calibration Data, ICLR 2025; COLA; CoverCal) involves no training and no sample weights.

**Preliminary experiments.**
- **Setup.** OPT-125M on a 16GB M3 laptop; 50% of MLP channels removed (125.2M → 96.9M parameters); pool of 2,000 C4 chunks × 512 tokens; budget 128.
- **Training and evaluation.** 150 KD steps with identical compute for every method; perplexity on WikiText-2 test and held-out C4.

| Recovery data | WikiText-2 | C4 |
|---|---|---|
| Dense / pruned, no recovery | 27.6 / 89.8 | 26.7 / 66.0 |
| Random (2 seeds) | 63.6 – 65.5 | 43.0 – 43.4 |
| Embedding k-means | 65.3 | 43.4 |
| Highest teacher–student KL (2 seeds) | **54.0 – 54.3** | 43.6 – 43.8 |
| Damage-weighted coverage (2 seeds) | 55.0 – 55.3 | 43.5 |
| CRAIG-KD (ours, weighted) | 67.4 | 48.4 |
| CRAIG-KD subset, unweighted | 58.4 | 43.5 |
| Whole pool, 600 distinct (reference) | 51.4 | 40.8 |

**Findings:**
- **Recovery data matters at equal compute.** 128-sequence subsets span 54–67 perplexity (seed noise ≈ ±1).
- **"Most-degraded-first" works on WikiText.** It comes within 2.7 points of using the whole pool with 6.4% of the data and is stable across seeds (spread 0.3 vs. 1.9 for random), but gives no gain on C4.
- **Damage-weighted coverage (F(S) = Σ_i KL_i · max_{j∈S} s_ij) matches highest-KL but does not beat it.** The two subsets share 86 of 128 sequences, so at this budget the damage signal carries the gain.
- **Weighted CRAIG-KD failed, and the ablation explains why.** The cluster-size weights are extreme (max 186 vs. mean 15.6) and let a few sequences dominate the Adam updates. The same subset without weights is second best (58.4).
- **The CRAIG gradient-error bound did not predict quality.** For example, highest-KL has the largest error but the best WikiText score.

**Planned experiments (by Dec 11).**
1. **When does coverage matter?** A budget sweep B ∈ {32, …, 512}: top-KL sequences should become redundant as B grows, so damage-weighted coverage should overtake highest-KL. We will also try random + damage-aware mixtures to recover C4 quality.
2. **Fixing the weights:** tempered γ^α, clipping, and weighted sampling instead of loss scaling.
3. **CREST-style re-selection** during recovery.
4. **Robustness:** 3 seeds for every method, harder pruning (channels and attention heads), and a domain analysis of the WikiText vs. C4 gap.
5. **Generality and demo:** Pythia-160M and Qwen2.5-0.5B (LoRA KD), zero-shot tasks, and a locally deployed pruned + distilled chat model.
