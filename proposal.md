# What Does Pruning Break, and What Brings It Back? Damage Maps and Recovery Laws for Pruned LLMs

CS 260D project proposal (v2) · Team: Ruibo Sun, Yidian Chen, Jingyu Huang · Code: `github.com/martinjingyu/cs260d-kd-coreset`

## 1. Problem and motivation
Structured pruning removes whole channels, heads or layers. Unlike unstructured sparsity, the model really gets smaller and faster, but quality drops sharply. Pruning papers usually report one number (perplexity, or an average over zero-shot tasks) and then recover with whatever data is at hand. This hides two questions that matter for anyone who wants to use a pruned model:

1. **What exactly breaks?** Is the damage uniform, or do some capabilities (math, code, factual knowledge, instruction following) collapse long before others? Does the pattern depend on model size, and on the model family?
2. **What brings it back, and how much does it take?** How does recovery depend on model size, pruning ratio, amount of recovery data, and *which* data is used?

We answer both questions systematically across four open model families, from 0.6B to 8B parameters. We then turn the answers into practical rules: how far a model of a given size can be pruned, how much recovery data it needs, and how to allocate that data across capabilities.

## 2. Approach

### 2.1 Models
Four families with different architectures and training recipes, all instruction-tuned and capped at 8B parameters:

| Family | Models | Notes |
|---|---|---|
| Qwen3 | 0.6B, 8B | Text-only, SwiGLU MLP, GQA. Used in non-thinking mode. Apache-2.0 |
| Llama-3 | Llama-3.2-3B, Llama-3.1-8B (Instruct) | Text-only, SwiGLU MLP, GQA. Gated on HuggingFace (license approval) |
| Gemma 4 | E2B, E4B (it) | GeGLU MLP; multimodal checkpoints (5.1B / 8.0B stored parameters, about 2B / 4B "effective"). Apache-2.0 |
| Ministral 3 (Mistral AI) | 3B, 8B (Instruct-2512, BF16 release) | Multimodal checkpoints (3.9B / 8.9B including the vision encoder). Apache-2.0 |

- **One pruning implementation.** All four families use gated MLPs (gate / up / down projections), so a single implementation covers them.
- **Multimodal checkpoints.** For Gemma 4 and Ministral 3 the main study prunes and evaluates only the language model and leaves the vision and audio encoders untouched. Section 2.6 studies what pruning does to vision.
- **What the four families buy us.** They tell us whether a damage pattern is a property of scale or of a particular training recipe.
- **Size axis for Gemma 4.** Its "effective" size differs from its stored size, so we report both and use effective size on the scaling axis.
- **Reference points (evaluation only).** NVIDIA's Llama-3.1-Minitron-4B Width and Depth, pruned from Llama-3.1-8B and distilled at scale, and their parent Llama-3.1-8B base model. We run the damage-map benchmarks on them but do not prune or train them. They show how far industrial-scale recovery gets.
  - Minitron starts from the base model, while we prune Llama-3.1-8B-Instruct.
  - So we compare retained fractions, each relative to its own dense parent, not absolute scores.

### 2.2 Damage map
- **Pruning methods.** Three methods, from coarse to fine (`kdcore/pruning/`). All are used in practice and all give real speed-ups.
  - **Depth.** Remove whole decoder layers, chosen by Block Influence, 1 − cos(x_in, x_out) (ShortGPT; NVIDIA's Minitron-Depth).
  - **Width.** Remove MLP channels in every layer, scored ‖W_down[:, c]‖ · ‖h_c‖ (Wanda-sp; Minitron-Width, FLAP).
  - **2:4 semi-structured.** Zero 2 of every 4 consecutive weights, chosen by the Wanda score |W| · ‖X‖. These run on the sparse tensor cores of Ampere-and-newer GPUs, including the RTX 4090.
- **Pruning levels.** Methods are compared at matched removal of decoder-block parameters, not at matched ratios.
  - Width and depth remove 15 / 25 / 35 / 45% of block parameters.
  - 2:4 has a fixed level of 50%.
- **Not included.** Attention heads are not pruned: in GQA models, attention holds a small share of the parameters.
- **Calibration data.** Pruning scores use 64 C4 chunks. An ablation swaps in math (GSM8K) or code (MBPP) text, to test whether the calibration data decides which capabilities survive.
- **Capabilities.** Knowledge (MMLU), commonsense (ARC-C, HellaSwag), math (GSM8K), code (MBPP/HumanEval), instruction following (IFEval), plus WikiText-2/C4 perplexity, all through lm-eval.
- **Damage metric.** Retained fraction per capability, score(pruned) / score(dense), plotted against model size, pruning method and level, and family.
  - We do not use perplexity as a damage measure for Gemma 4. The instruction-tuned checkpoints score about 220 on WikiText-2 even when dense, and pruning can lower that number.
  - For every configuration we also record prefill latency, decode throughput and peak memory.

This needs only pruning and inference. Every model fits on one RTX 4090 in bf16.

### 2.3 Recovery without an online teacher
Online KD needs the teacher and the student in memory at the same time, plus the student's gradients and optimizer state. That does not fit on a 24GB GPU beyond ~1B parameters. We instead split recovery into two stages that never share the GPU:

1. **Offline teacher.** The dense model answers a pool of prompts. We store the answers and, at no extra cost, the top-20 next-token probabilities at every position.
   - **Ablation:** the largest model of the same family (Qwen3-8B, Llama-3.1-8B, Gemma-4-E4B, Ministral-3-8B) teaches all smaller students. The tokenizer is shared within a family, so the stored probabilities stay usable.
2. **LoRA recovery.** The pruned student is trained with bf16 LoRA on the stored answers. We do not use QLoRA: 4-bit quantization adds damage of its own and would blur the measurement of what recovery repairs. Even the 8B students fit on one RTX 4090 in bf16 once pruned, with gradient checkpointing. The loss is cross-entropy on the answer tokens, optionally plus KL to the stored top-k distribution.

Prompts come from the training splits of public datasets, grouped by capability (general instructions, math, code, knowledge QA). Benchmark test sets are never used for training.

### 2.4 Damage-aware data allocation (the data-selection part)
Given a fixed recovery budget of N prompts, how should they be split across capabilities and chosen within each capability? We compare:
- **Uniform:** random prompts, equal mix.
- **Damage-proportional allocation:** more prompts for capabilities that the damage map shows are most broken.
- **Highest-damage selection:** within a capability, prompts whose teacher answer the student finds least likely (largest NLL gap between student and teacher, computed offline).
- **Damage-weighted coverage:** facility location over prompt embeddings, with each prompt weighted by its damage, F(S) = Σ_i d_i · max_{j∈S} s_ij. This keeps diversity while focusing on damage.

### 2.5 Recovery laws
We vary family, model size, pruning method and level, budget N ∈ {1k, 4k, 16k} prompts, LoRA rank, and the allocation rule. For each capability we measure the **recovered fraction**, (score_rec − score_pruned) / (score_dense − score_pruned). We want to know:
- Do larger models lose less to pruning, and do they recover faster per example? Is this the same across families?
- Which capabilities come back first, and which never fully come back?
- Where is the limit: at which pruning level does LoRA recovery stop working? Does this limit move with size, and does it differ between depth, width and 2:4?
- When does damage-aware allocation beat uniform data, and does the gap shrink as N grows?

### 2.6 Extension: what does pruning do to vision-language models?
Gemma 4 (E2B, E4B) and Ministral 3 (3B, 8B) are vision-language models: a vision encoder turns the image into tokens, and the language model reasons over them together with the text. This lets us ask how pruning affects seeing, not just text.
- **Does pruning the language model hurt vision more than text?** We prune only the language model, as in 2.2, and compare the retained fraction on vision tasks with that on text tasks. Visual grounding may sit in the MLP channels that a text-only calibration set rates as unimportant. If so, calibrating on image–text data should change which channels survive.
- **Which part is safer to prune?** We compare three settings at matched parameter savings: pruning the language model, pruning the vision encoder (MLP channels in its layers), and dropping visual tokens before they enter the language model.
- **Which vision skills break first?**
  - Hallucination: POPE.
  - Reading text and charts in images: TextVQA, ChartQA, DocVQA.
  - General visual question answering and reasoning: MMBench, MMMU.

  Each skill gets its own entry in the damage map.
- **Does text-only recovery bring vision back?** We recover the pruned model with the text-only pipeline of 2.3 and test whether vision recovers too. We then compare with a budget-matched mix of image–text answers from the dense model. If vision recovers from text alone, recovery is cheap. If it does not, the recovery data must match the modality, which is a direct data-selection result.

Vision evaluation runs through lmms-eval. All four checkpoints fit on one RTX 4090 for inference. Yidian Chen runs this part in parallel with the text study.

## 3. Related work
- **Pruning and recovery.** These methods recover on fixed data and do not ask which data to use or how much.
  - LLM-Pruner: LoRA recovery on Alpaca.
  - Sheared-LLaMA and Minitron: prune, then large-scale KD.
  - FLAP: training-free bias compensation.
  - ShortGPT: layer removal.
- **Self-generated recovery data.** Self-Data Distillation (Thangarasa et al., 2024) fine-tunes pruned models on answers regenerated by the original model. We build on this, but study how that data is allocated and selected, across sizes and families.
- **Evaluating compressed models.** LLM-KICK (Jaiswal et al., ICLR 2024) shows that perplexity hides knowledge loss in compressed LLMs. We extend this to a per-capability map across sizes, families and pruning ratios, and connect it to recovery.
- **Recovery data selection.** PASER (ICLR 2026) clusters instructions and favors the most degraded capabilities for SFT recovery of 7B models. We test this idea across scale, under a fixed budget, and against coverage-based selection.
- **Data selection for training.** CRAIG, CREST and S2L from the course; our pilot below tests CRAIG directly on the distillation loss.

## 4. Pilot study (completed)
A small study on OPT-125M motivated the new design. We removed 50% of MLP channels (125.2M → 96.9M parameters), which raised WikiText-2 perplexity from 27.6 to 89.8. We then ran online KD from the dense model for 150 steps on 128 of 2,000 C4 chunks. Every method got the same compute.

| Recovery data (equal compute) | WikiText-2 | C4 |
|---|---|---|
| Dense / pruned, no recovery | 27.6 / 89.8 | 26.7 / 66.0 |
| Random 128 (2 seeds) | 63.6 – 65.5 | 43.0 – 43.4 |
| Embedding k-means | 65.3 | 43.4 |
| Highest teacher–student KL (2 seeds) | **54.0 – 54.3** | 43.6 – 43.8 |
| Damage-weighted coverage (2 seeds) | 55.0 – 55.3 | 43.5 |
| CRAIG on the KD gradient, weighted | 67.4 | 48.4 |
| Same subset, unweighted | 58.4 | 43.5 |
| Whole pool (reference) | 51.4 | 40.8 |

What we learned:
1. **The choice of recovery data matters.** At equal compute, 128-sequence subsets span 54–67 perplexity, against about ±1 seed noise.
2. **Focusing on damage works.** Picking the sequences the pruned model gets most wrong comes within 2.7 points of the whole pool with 6.4% of the data. With a teacher as the label source, "hard" means "broken", not "mislabeled".
3. **Gains depend on the evaluation domain.** Damage-based selection helps a lot on WikiText but not on C4. A single perplexity number cannot tell us what was repaired. This is the main reason for the per-capability damage map.
4. **Classic coreset weighting fails here.** CRAIG's cluster-size weights (up to 186× the mean) let a few sequences dominate Adam updates, and the result is the worst of all methods.

## 5. Plan until Dec 11
| Dates | Work |
|---|---|
| Nov 29 (done) | Pruning ported to all four families: depth, width and 2:4, including the language model of the multimodal checkpoints. Smoke-tested on Qwen3-0.6B, Llama-3.2-3B, Gemma-4-E2B and Ministral-3-3B |
| Nov 30 – Dec 2 | Set up lm-eval; damage map for the four small models (Qwen3-0.6B, Llama-3.2-3B, Gemma-4-E2B, Ministral-3-3B) |
| Dec 3 – 5 | Damage map for the four 8B-class models and the three reference checkpoints; generate and store teacher answers and top-k probabilities |
| Dec 5 – 9 | LoRA recovery grid: full grid for width pruning on Qwen3 (size × level × budget × allocation), selected points for depth, 2:4 and the other three families; denser grids on the school cluster if granted |
| Dec 10 – 11 | Fit recovery curves, cross-family comparison, final report |
| In parallel (Dec 1 – 9) | Vision extension (2.6, Yidian Chen): lmms-eval setup; vision damage map for Gemma 4 and Ministral 3; language-model vs. vision-encoder vs. visual-token pruning; text-only vs. image–text recovery |

**Compute.** One RTX 4090 (24GB) covers:
- the full damage map for all 8 models, plus the three reference checkpoints;
- the full recovery grid for Qwen3-0.6B and the 2–4B models;
- selected 8B points with bf16 LoRA.

We are requesting time on the school cluster for denser recovery grids on the 8B models and the other families.

**Risks and fallbacks.**
- If LoRA cannot recover heavy pruning, that limit becomes a reported result, and we add full fine-tuning for the small models.
- Block Influence can remove layers that other layers depend on. On Gemma-4-E2B, it removes the last layers that reuse earlier layers' K/V, and the model collapses. If this holds for other models, we switch depth pruning to a loss-based layer score: the perplexity increase when a layer is skipped.
- If time is short, we cut in this order:
  1. the recovery points for depth and 2:4 (their damage maps stay);
  2. the calibration-data ablation;
  3. the recovery grids for Ministral 3 and Gemma 4 (their damage maps stay).
- For the vision extension, the minimum deliverable is the vision damage map for language-model pruning. Vision-encoder and visual-token pruning, and image–text recovery, come after it.
