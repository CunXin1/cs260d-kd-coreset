# What Does Pruning Break, and What Brings It Back? Damage Maps and Recovery Laws for Pruned LLMs

CS 260D project proposal (v2) · Team: Ruibo Sun, Yidian Chen, Jingyu Huang · Code: `github.com/martinjingyu/cs260d-kd-coreset`

## 1. Problem and motivation
Structured pruning removes whole channels, heads or layers. Unlike unstructured sparsity, the model really gets smaller and faster, but quality drops sharply. Pruning papers usually report one number (perplexity, or an average over zero-shot tasks) and then recover with whatever data is at hand. This hides two questions that matter for anyone who wants to use a pruned model:

1. **What exactly breaks?** Is the damage uniform, or do some capabilities (math, code, factual knowledge, instruction following) collapse long before others? Does the pattern depend on model size, and on the model family?
2. **What brings it back, and how much does it take?** How does recovery depend on model size, pruning ratio, amount of recovery data, and *which* data is used?

We answer both questions systematically across three open model families, from 1.7B to 8B parameters. We then turn the answers into practical rules: how far a model of a given size can be pruned, how much recovery data it needs, and how to allocate that data across capabilities.

## 2. Approach

### 2.1 Models
Three families with different architectures and training recipes, a small and a large model each, all instruction-tuned and capped at 8B parameters:

| Family | Models | How the vendor built them | Notes |
|---|---|---|---|
| Qwen3 | 1.7B, 8B | Trained independently; the small models learn from larger Qwen3 models by strong-to-weak distillation (Qwen3 technical report) | Text-only, SwiGLU MLP, GQA. Used in non-thinking mode. Apache-2.0 |
| Gemma 4 | E2B, E4B (it) | Not stated in the Gemma 4 technical report. Per-layer embeddings as in Gemma 3n; KV cache shared by 20 of 35 (E2B) and 18 of 42 (E4B) layers | GeGLU MLP; multimodal checkpoints (5.1B / 8.0B stored parameters, about 2B / 4B "effective"). Apache-2.0 |
| Ministral 3 (Mistral AI) | 3B, 8B (Instruct-2512, BF16 release) | Pruned (layers and MLP width) and distilled from Mistral Small 3.1, 24B → 14B → 8B → 3B ("cascade distillation", Ministral 3 paper) | Multimodal checkpoints (3.9B / 8.9B including the vision encoder). Apache-2.0 |

- **Why these six.** Qwen3-0.6B collapsed to chance-level scores after removing only 15% of its block parameters (§4), so it says little about recovery; Qwen3-1.7B replaces it. Llama-3.2-3B / 3.1-8B were dropped to keep the grid affordable. Ministral 3 adds a contrast: its models have already been pruned once by their vendor, so we can ask whether a pruned-and-distilled model is more fragile when pruned again.
- **One pruning implementation.** All three families use gated MLPs (gate / up / down projections), so a single implementation covers them.
- **Multimodal checkpoints.** For Gemma 4 and Ministral 3 the main study prunes and evaluates only the language model and leaves the vision and audio encoders untouched. Section 2.6 studies what pruning does to vision.
- **What the three families buy us.** They tell us whether a damage pattern is a property of scale or of a particular training recipe.
- **Size axis for Gemma 4.** Its "effective" size differs from its stored size, so we report both and use effective size on the scaling axis.
- **Reference points (evaluation only).** Two industrial prune-and-distill results, each with its parent. We run the damage-map benchmarks on them but do not prune or train them. They show how far industrial-scale recovery gets.
  - NVIDIA's Llama-3.1-Minitron-4B Width and Depth, pruned from the Llama-3.1-8B base model and distilled at scale. As base models they are evaluated with few-shot prompts.
  - Mistral Small 3.1 (24B), the parent of Ministral 3 3B / 8B. In bf16 it needs 48GB, so on the RTX 4090 we evaluate it in 4-bit (NF4) as a provisional baseline, and in bf16 on the school cluster.
  - We compare retained fractions, each relative to its own dense parent, not absolute scores.

### 2.2 Damage map
- **Pruning methods.** Three methods, from coarse to fine (`kdcore/pruning/`). All are used in practice and all give real speed-ups.
  - **Depth.** Remove whole decoder layers greedily, one at a time: try skipping each remaining layer and remove the one whose absence raises the calibration loss least (the PPL criterion of Shortened LLaMA). One-shot Block Influence, 1 − cos(x_in, x_out) (ShortGPT; Minitron-Depth), ignores how removed layers interact: on Qwen3-1.7B at 20% removal it gives WikiText-2 perplexity 107 against 24 for the greedy criterion, and on Gemma 4 it removes the layers that reuse earlier layers' K/V and the model collapses.
  - **Width.** Remove MLP channels in every layer, scored ‖W_down[:, c]‖ · ‖h_c‖ (Wanda-sp; Minitron-Width, FLAP). The removed channels' mean contribution is folded into a down-projection bias (FLAP's bias compensation); on Qwen3-1.7B at 20% removal this lowers perplexity from 25.8 to 23.6.
  - **2:4 semi-structured.** Zero 2 of every 4 consecutive weights, chosen by the Wanda score |W| · ‖X‖. These run on the sparse tensor cores of Ampere-and-newer GPUs, including the RTX 4090.
- **Pruning levels.** Methods are compared at matched removal of decoder-block parameters, not at matched ratios. Pruning takes minutes per setting, so the grid is set by evaluation and recovery cost: 7 settings per model.
  - Width removes 20 / 30 / 40% of block parameters (it degrades slowly), depth 10 / 20 / 30% (it collapses early). They meet at 20% and 30%.
  - 2:4 has a fixed level of 50%. Other N:M patterns (e.g. 3:4, 25%) have no hardware support, so they would not run faster or use less memory.
- **Not included.** Attention heads are not pruned: in GQA models, attention holds a small share of the parameters.
- **Calibration data.** Pruning scores use 64 chunks of 512 tokens of chat-format data: recovery-pool prompts from all 7 capabilities (train splits), answered by the dense model itself in its chat template (`chat_calibration`, cached per model). The usual plain web text (C4) is an ablation, and so are math (GSM8K) and code (MBPP) text. The choice matters a great deal for instruct models (§4, finding 3).
- **Capabilities.** A fixed 1,000-question suite in 7 capabilities, each with easy / medium / hard items: knowledge (MMLU), reasoning (ARC-Easy / Challenge), language (HellaSwag, Winogrande), math (GSM8K), calculation (arithmetic, up to 4×3-digit multiplication), code (HumanEval, MBPP, executed against unit tests), instruction following (IFEval). Plus WikiText-2 perplexity. Multiple choice is scored by log-likelihood; the rest by greedy generation with the model's chat template. The 7 capabilities are the same as those of the recovery prompt pool, so damage per capability maps directly to an allocation of recovery data. We report a 7-axis radar chart per model.
  - Sizes: knowledge 210, reasoning 160, language 200, math 100, calculation 150, code 100, instruction following 80. Multiple choice (570 items) is cheap, so those axes are large; generation (430 items) dominates evaluation time.
  - Every axis keeps room to fall: the hard calculation tier uses 3×2- and 3×3-digit products and a·b + c, solved about half the time by the dense models. (4×3-digit products and (a + b)·c − d, used in the first suite, were solved 5% and 0% of the time.)
- **Damage metric.** Per capability, of the questions the dense model answers correctly, the fraction the pruned model still answers correctly. Questions the dense model already fails cannot show damage, so this avoids floor and ceiling effects. We also report accuracy, with multiple choice compared against chance (0.25, or 0.5 for Winogrande). Plotted against model size, pruning method and level, and family.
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
Pruning one setting takes minutes, recovering it takes hours, so we do not recover all 42 settings. The damage map picks two candidates per model:
- **accuracy-first:** the most compressed setting that keeps about 90% of the dense score (likely a width setting);
- **speed-first:** depth or 2:4, which lose more but run faster. Depth-pruned models look worse right after pruning and can recover a lot (Minitron), so judging them before recovery would be misleading.

We recover both candidates of every model at N ∈ {1k, 4k, 16k} prompts (36 runs), compare the four allocation rules on two models at one budget (8 runs), and report each model's best setting after recovery. For each capability we measure the **recovered fraction**, (score_rec − score_pruned) / (score_dense − score_pruned). We want to know:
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

**First v2 findings.** Findings 1, 2 and 4 come from the first 680-question suite and the first pruning version (one-shot Block Influence for depth, no bias compensation for width); finding 3 from the current suite and methods.
1. **Small models have no slack to prune.** Qwen3-0.6B (dense 0.535 overall) falls to 0.16 after removing only 15% of block parameters by width. MMLU and ARC drop to chance, and code and arithmetic to 0; the model also stops obeying the non-thinking mode. WikiText-2 perplexity only rises from 17.8 to 36.5, so it hides the collapse. Removing 25–45% stays at the same floor (0.13–0.14). We therefore study Qwen3 at 1.7B and 8B.
2. **Depth hurts more than width, even after industrial recovery.** Relative to Llama-3.1-8B, Minitron-4B-Width keeps 87% of GSM8K accuracy (0.48 vs. 0.55) and Minitron-4B-Depth 47% (0.26).
3. **Calibrate an instruct model on chat data, not web text** (Qwen3-1.7B, 1,000-question suite; fraction of the items the dense model answers correctly that the pruned model still answers correctly):

   | Setting / calibration | WikiText-2 ppl | Knowledge | Reasoning | Language | Math | Calculation | Code | Instruction |
   |---|---|---|---|---|---|---|---|---|
   | Width 20% / C4 | 23.6 | 0.24 | 0.26 | 0.78 | 0.04 | 0.03 | 0.00 | 0.14 |
   | Width 20% / chat | 25.3 | **0.72** | **0.78** | 0.74 | **0.66** | **0.46** | **0.20** | **0.59** |
   | Depth 10% / C4 | 15.9 | 0.36 | 0.51 | 0.78 | 0.12 | 0.71 | 0.20 | 0.36 |
   | Depth 10% / chat | 18.9 | **0.57** | **0.60** | 0.70 | **0.29** | 0.38 | **0.33** | 0.25 |

   - At the same size, chat-format calibration turns a width-pruned model that has lost almost every generative skill into one that keeps most of them. Perplexity points the wrong way.
   - Web-text calibration mainly removes what instruction tuning added. Scored on the option texts instead of the letters (cloze), the C4-pruned model still keeps 56% of MMLU (letters: 24%); it ignores the non-thinking mode and drifts off topic. Plain text never exercises chat turns or answer formats, so the channels that carry them look unimportant.
   - Depth pruning gains less consistently: knowledge, reasoning, math and code improve, arithmetic and instruction following drop. Whole layers are chosen, so a different calibration set removes different layers.
   - All main runs therefore use chat calibration; the C4 runs are kept as the ablation (`results/pruning_c4/`, `results/eval_c4/`, `results/ablations/`).
4. **One-shot layer selection is fragile.** With Block Influence, depth pruning at 35% removal pushes WikiText-2 perplexity above 1,000 for 7 of the 8 models we pruned, and both Gemma 4 models collapse at 25%. This led us to the greedy loss-based criterion of §2.2.

## 5. Plan until Dec 11
| Dates | Work |
|---|---|
| Nov 29 (done) | Depth (greedy, loss-based), width (with bias compensation) and 2:4 pruning for all models, including the language model of the multimodal checkpoints; 1,000-question evaluation suite; dense baselines; 42 pruning recipes (6 models × 7 settings); a 55k-prompt recovery pool from train splits |
| Nov 30 – Dec 2 | Damage map for all 6 models and the reference checkpoints; pick two recovery candidates per model |
| Dec 3 – 5 | Generate and store teacher answers and top-k probabilities |
| Dec 5 – 9 | LoRA recovery: 2 candidates × 6 models × 3 budgets, allocation rules on two models; 8B runs on the school cluster if granted |
| Dec 10 – 11 | Fit recovery curves, cross-family comparison, final report |
| In parallel (Dec 1 – 9) | Vision extension (2.6, Yidian Chen): lmms-eval setup; vision damage map for Gemma 4 and Ministral 3; language-model vs. vision-encoder vs. visual-token pruning; text-only vs. image–text recovery |

**Compute.** One RTX 4090 (24GB) covers:
- the full damage map for all 6 models, plus the reference checkpoints (Mistral Small 3.1 in 4-bit);
- the recovery runs for the 1.7–4B models;
- selected 8B points with bf16 LoRA.

We are requesting time on the school cluster for denser recovery grids on the 8B models and the other families.

**Risks and fallbacks.**
- If LoRA cannot recover heavy pruning, that limit becomes a reported result, and we add full fine-tuning for the small models.
- If time is short, we cut in this order:
  1. the recovery points for depth and 2:4 (their damage maps stay);
  2. the calibration-data ablation;
  3. the recovery grids for Ministral 3 and Gemma 4 (their damage maps stay).
- For the vision extension, the minimum deliverable is the vision damage map for language-model pruning. Vision-encoder and visual-token pruning, and image–text recovery, come after it.
