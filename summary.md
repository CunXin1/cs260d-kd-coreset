**What Does Pruning Break, and What Brings It Back? Damage Maps and Recovery Laws for Pruned LLMs**

CS 260D project summary · Team: Ruibo Sun, Yidian Chen, Jingyu Huang · Code: github.com/martinjingyu/cs260d-kd-coreset

**Problem.** Structured pruning makes LLMs smaller and faster, but quality drops, and papers usually report the damage as one perplexity or average score. We ask: (1) **what exactly breaks**, which capabilities, and how this depends on model size and family; (2) **what brings it back**, how recovery depends on size, pruning method and level, and the amount and choice of recovery data. The goal is practical rules: how far to prune, how much recovery data to use, and how to allocate it.

**Approach.**
- **Models.** Three open instruct families, a small and a large model each: Qwen3 1.7B / 8B, Gemma 4 E2B / E4B, Ministral 3 3B / 8B (for the multimodal checkpoints only the language model is pruned). Evaluated only, as industrial references: NVIDIA's Minitron-4B Width / Depth with their parent Llama-3.1-8B, and Mistral Small 3.1 (24B), the parent of Ministral 3.
- **Pruning.** Depth (remove whole layers, greedily by calibration loss), width (MLP channels by Wanda-sp score, with FLAP bias compensation), and 2:4 sparsity (Wanda score, sparse tensor cores). Width removes 20 / 30 / 40% of block parameters, depth 10 / 20 / 30%, 2:4 50%. Scores use chat-format calibration data.
- **Damage map.** A fixed 1,000-question suite in 7 capabilities (knowledge, reasoning, language, math, calculation, code, instruction following), each with easy / medium / hard items. Damage = the share of the dense model's correct answers that the pruned model loses; we also record latency and memory.
- **Recovery without an online teacher.** The dense model answers about 21k train-split prompts offline; we store the answers and top-20 token probabilities. The pruned model is trained on them with bf16 LoRA (cross-entropy plus KL). Teacher and student never share the GPU, so 8B models fit on one RTX 4090.
- **Data allocation and recovery laws.** Under budgets of 1k / 4k / 16k prompts we compare uniform, damage-proportional, highest-damage and damage-weighted coverage (facility location F(S) = Σ_i d_i · max_{j∈S} s_ij). Two settings per model are recovered (accuracy-first and speed-first), and we fit the recovered fraction against size, method, level and budget.
- **Vision extension (Yidian Chen).** Does pruning the language model hurt vision more than text, and does text-only recovery bring vision back?

**Related work.** LLM-Pruner, Sheared-LLaMA, Minitron and FLAP prune and recover on fixed data; Self-Data Distillation regenerates recovery data with the original model; LLM-KICK shows that perplexity hides knowledge loss; PASER favors degraded capabilities for recovery. We add per-capability damage maps across sizes and families, tied to data allocation and recovery curves.

**First results.**
- **Pilot (OPT-125M, 50% of MLP channels removed).** At equal compute, recovering on the 6.4% of the data the pruned model gets most wrong comes within 2.7 perplexity points of using the whole pool; random subsets of the same size are about 10 points worse.
- **Calibrate instruct models on chat data, not web text.** Qwen3-1.7B with 20% of block parameters removed by width; numbers are the share of the dense model's correct answers kept:

  | Calibration | Knowledge | Math | Code | Instructions | Perplexity |
  |---|---|---|---|---|---|
  | Web text (C4) | 0.24 | 0.04 | 0.00 | 0.14 | 23.6 |
  | Chat format | 0.72 | 0.66 | 0.20 | 0.59 | 25.3 |

  Perplexity points the wrong way. Scored on option texts instead of letters, the C4-pruned model still keeps 56% of its knowledge answers: web-text calibration mainly removes what instruction tuning added.
- **Small models have no slack.** Qwen3-0.6B collapses after 15% width pruning (MMLU at chance, code at 0) while its perplexity only rises from 17.8 to 36.5.
- **Depth hurts more than width, even after industrial recovery.** Relative to their parent, Minitron-4B-Width keeps 87% of GSM8K accuracy and Minitron-4B-Depth 47%.

**Plan.** Done (Nov 29): pruning, evaluation suite, dense baselines, recovery pool and code. Nov 30 – Dec 2: damage map for all models and references. Dec 3 – 9: teacher answers and LoRA recovery (8B runs on the school cluster if granted); vision extension in parallel. Dec 10 – 11: recovery curves and report. If LoRA cannot recover heavy pruning, that limit is itself a result; if time is short, recovery for depth and 2:4 is cut first.
