**What Does Pruning Break, and What Brings It Back? Damage Maps and Recovery Laws for Pruned LLMs**
CS 260D (v2) · Team: Ruibo Sun, Yidian Chen, Jingyu Huang

**Problem.** Structured pruning really makes LLMs smaller and faster, but quality drops sharply. Papers usually summarize the damage with a single perplexity or average score. We ask two questions:
1. **What exactly breaks?** Do math, code, knowledge and instruction following degrade at the same rate, and how does this depend on model size and model family?
2. **What brings it back?** How does recovery depend on model size, pruning ratio, amount of recovery data, and which data is used?

The goal is practical rules: how far a model can be pruned, how much recovery data it needs, and how to allocate that data across capabilities.

**Approach.**
- **Models.** Three open families, a small and a large model each, 1.7B to 8B, all with gated MLPs, so one pruning implementation covers them. For the multimodal Gemma 4 and Ministral 3 checkpoints we prune only the language model.
  - Qwen3: 1.7B, 8B (trained independently, distilled from larger Qwen3 models)
  - Gemma 4: E2B, E4B
  - Ministral 3: 3B, 8B (themselves pruned and distilled from Mistral Small 3.1 by Mistral AI)
  - Reference only (evaluated, not pruned or trained): two industrial prune-and-distill results with their parents. NVIDIA's Llama-3.1-Minitron-4B Width / Depth with Llama-3.1-8B, and Mistral Small 3.1 (24B), the parent of Ministral 3. Scores are compared as retained fractions relative to each parent. Mistral Small 3.1 is evaluated in 4-bit on the 4090 for now, and in bf16 on the school cluster later.
- **Pruning methods.** Three methods, all used in practice and all giving real speed-ups:
  - depth: remove whole layers, greedily and one at a time, choosing the layer whose removal raises the calibration loss least (Shortened LLaMA's criterion). This cuts Qwen3-1.7B's perplexity at 20% removal from 107 (one-shot Block Influence) to 24;
  - width: remove MLP channels by Wanda-sp score, with FLAP's bias compensation for the removed channels;
  - 2:4 semi-structured sparsity: Wanda score, run on sparse tensor cores.

  Width and depth are compared at matched removal of block parameters. Width uses 20 / 30 / 40% (it degrades slowly), depth 10 / 20 / 30% (it collapses early), and 2:4 is fixed at 50%: 7 settings per model. Pruning scores are computed on chat-format calibration data: training prompts answered by the dense model in its own chat template. Plain web text (C4) is kept as an ablation (see findings).
- **Damage map.** For each model and pruning setting we measure each capability on a fixed 1,000-question suite in the same 7 capabilities as the recovery data (knowledge, reasoning, language, math, calculation, code, instruction following), each with easy / medium / hard items, plus perplexity, latency and memory. Damage is measured on the questions the dense model answers correctly: the fraction the pruned model still gets right. We report it as 7-axis radar charts.
- **Recovery without an online teacher.** The dense model answers a prompt pool offline; we store the answers and the top-20 token probabilities. The pruned model is then trained with bf16 LoRA on these answers. Teacher and student never share the GPU, so every model fits on one RTX 4090.
- **Damage-aware data allocation.** Under a fixed budget, we compare four rules:
  - uniform data;
  - allocation proportional to each capability's damage;
  - highest-damage prompts;
  - damage-weighted coverage, a facility location F(S) = Σ_i d_i · max_{j∈S} s_ij.
- **Recovery laws.** Pruning takes minutes but recovery takes hours, so we do not recover every setting. For each model the damage map picks two candidates: an accuracy-first one (the most compressed setting that keeps about 90% of the score) and a speed-first one (depth or 2:4). We recover both at budgets of 1k / 4k / 16k prompts, compare the allocation rules on two models, and report each model's best setting after recovery.
- **Vision extension.** Gemma 4 and Ministral 3 are vision-language models, so we also ask what pruning does to seeing:
  - Does pruning the language model hurt vision (POPE, TextVQA, ChartQA, MMBench, MMMU) more than text?
  - Is it safer to prune the language model, the vision encoder, or the visual tokens?
  - Does text-only recovery bring vision back, or must the recovery data include images?

**Related work.**
- LLM-Pruner, Sheared-LLaMA, Minitron and FLAP prune and recover on fixed data.
- Self-Data Distillation regenerates recovery data with the original model.
- LLM-KICK shows that perplexity hides knowledge loss.
- PASER favors degraded capabilities for SFT recovery at 7B.

We add a per-capability map across sizes and families, and connect it to data allocation and recovery curves.

**Pilot study (done).** OPT-125M with 50% of MLP channels removed: WikiText-2 perplexity goes from 27.6 to 89.8. We then ran online KD on 128 of 2,000 C4 chunks with equal compute for every method.

| Recovery data | WikiText-2 | C4 |
|---|---|---|
| No recovery | 89.8 | 66.0 |
| Random (2 seeds) | 63.6 – 65.5 | 43.0 – 43.4 |
| Highest teacher–student KL (2 seeds) | **54.0 – 54.3** | 43.6 – 43.8 |
| Damage-weighted coverage (2 seeds) | 55.0 – 55.3 | 43.5 |
| CRAIG on the KD gradient, weighted | 67.4 | 48.4 |
| Whole pool (reference) | 51.4 | 40.8 |

What we learned:
- **The choice of data matters.** The subsets span 54–67 perplexity, against about ±1 seed noise.
- **Focusing on damage works.** It comes within 2.7 points of the whole pool using 6.4% of the data.
- **One perplexity number cannot tell us what was repaired.** The gain shows up on WikiText but not on C4. This motivates the per-capability damage map.
- **CRAIG's cluster-size weights fail under Adam.** They let a few sequences dominate the updates.

**First v2 findings.**
- **Calibrate an instruct model on chat data, not web text.** Pruning Qwen3-1.7B by 20% width with the usual C4 calibration keeps only 4% of the GSM8K problems the dense model solves, 0% of the code and 14% of the instructions, and MMLU/ARC fall to chance. Calibrating on chat-format data instead keeps 66%, 20% and 59%, and 72–78% on MMLU/ARC, at the same size. Perplexity points the wrong way (23.6 vs. 25.3). Scored on the option texts rather than letters, C4-pruned MMLU still keeps 56%: web-text calibration removes what instruction tuning added (answer formats, chat behavior) more than the knowledge itself. Depth pruning gains less consistently (knowledge, math, code up; arithmetic, instructions down).
- **Small models have no slack to prune** (first, 680-question suite). Qwen3-0.6B (dense 0.535 overall) falls to 0.16 after removing only 15% of block parameters by width. MMLU and ARC drop to chance, and code and arithmetic to 0. Perplexity only rises from 17.8 to 36.5, so it hides the collapse. Deeper cuts (25–45%) stay at the same floor. We therefore study Qwen3 at 1.7B and 8B.
- **Depth hurts more than width, even after industrial recovery.** Relative to Llama-3.1-8B, Minitron-4B-Width keeps 87% of GSM8K accuracy and Minitron-4B-Depth 47%. Without recovery, our depth pruning at 35% removal pushes WikiText-2 perplexity above 1,000 for 7 of the 8 models we pruned (Llama-3.2-3B: 9.7 → 316). Both Gemma 4 models already collapse at 25%, because their tail layers share KV caches.

**Plan (by Dec 11).**
- **Nov 29 (done):** depth, width and 2:4 pruning for all models; a 1,000-question suite (7 capabilities × easy / medium / hard); dense baselines; 42 pruning recipes (6 models × 7 settings); a 55k-prompt recovery pool.
- **Nov 30 – Dec 2:** damage map for all 6 models and the references; generate teacher answers.
- **Dec 5 – 9:** LoRA recovery grid: full for width pruning on Qwen3, selected points for the other methods and families. Denser grids on the school cluster if granted.
- **Dec 10 – 11:** recovery curves, cross-family comparison, report.
- **In parallel (Dec 1 – 9):** vision extension on Gemma 4 and Ministral 3, run by Yidian Chen.

**Fallbacks.**
- If LoRA cannot recover heavy pruning, we report that limit and use full fine-tuning on the small models.
- If time is short, we drop the recovery points for depth and 2:4 first, then the recovery grids for Ministral 3 and Gemma 4. All damage maps stay.
