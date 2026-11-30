**What Does Pruning Break, and What Brings It Back? Damage Maps and Recovery Laws for Pruned LLMs**
CS 260D (v2) · Team: Ruibo Sun, Yidian Chen, Jingyu Huang

**Problem.** Structured pruning really makes LLMs smaller and faster, but quality drops sharply. Papers usually summarize the damage with a single perplexity or average score. We ask two questions:
1. **What exactly breaks?** Do math, code, knowledge and instruction following degrade at the same rate, and how does this depend on model size and model family?
2. **What brings it back?** How does recovery depend on model size, pruning ratio, amount of recovery data, and which data is used?

The goal is practical rules: how far a model can be pruned, how much recovery data it needs, and how to allocate that data across capabilities.

**Approach.**
- **Models.** Four open families, 0.6B to 8B, all with gated MLPs, so one pruning implementation covers them. For the multimodal Gemma 4 and Ministral 3 checkpoints we prune only the language model.
  - Qwen3: 0.6B, 8B
  - Llama-3: 3.2-3B, 3.1-8B
  - Gemma 4: E2B, E4B
  - Ministral 3: 3B, 8B
  - Reference only (evaluated, not pruned or trained): NVIDIA's Llama-3.1-Minitron-4B Width / Depth and their parent Llama-3.1-8B. Scores are compared as retained fractions relative to each parent.
- **Pruning methods.** Three methods, all used in practice and all giving real speed-ups:
  - depth: remove whole layers by Block Influence;
  - width: remove MLP channels by Wanda-sp score;
  - 2:4 semi-structured sparsity: Wanda score, run on sparse tensor cores.

  Methods are compared at matched removal of block parameters: 15–45% for depth and width, and the fixed 50% for 2:4.
- **Damage map.** For each model and pruning setting we measure the retained fraction of each capability (MMLU, ARC-C, HellaSwag, GSM8K, MBPP/HumanEval, IFEval and perplexity), plus latency and memory.
- **Recovery without an online teacher.** The dense model answers a prompt pool offline; we store the answers and the top-20 token probabilities. The pruned model is then trained with bf16 LoRA on these answers. Teacher and student never share the GPU, so every model fits on one RTX 4090.
- **Damage-aware data allocation.** Under a fixed budget, we compare four rules:
  - uniform data;
  - allocation proportional to each capability's damage;
  - highest-damage prompts;
  - damage-weighted coverage, a facility location F(S) = Σ_i d_i · max_{j∈S} s_ij.
- **Recovery laws.** We vary family × size × pruning method and level × budget (1k–16k prompts) × allocation rule and measure the recovered fraction of each capability.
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

**Plan (by Dec 11).**
- **Nov 29 (done):** depth, width and 2:4 pruning ported to all four families and smoke-tested.
- **Nov 30 – Dec 2:** lm-eval setup; damage map for the four small models.
- **Dec 3 – 5:** damage map for the four 8B-class models and the references; generate teacher answers.
- **Dec 5 – 9:** LoRA recovery grid: full for width pruning on Qwen3, selected points for the other methods and families. Denser grids on the school cluster if granted.
- **Dec 10 – 11:** recovery curves, cross-family comparison, report.
- **In parallel (Dec 1 – 9):** vision extension on Gemma 4 and Ministral 3, run by Yidian Chen.

**Fallbacks.**
- If LoRA cannot recover heavy pruning, we report that limit and use full fine-tuning on the small models.
- If time is short, we drop the recovery points for depth and 2:4 first, then the recovery grids for Ministral 3 and Gemma 4. All damage maps stay.
