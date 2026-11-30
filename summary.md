**What Does Pruning Break, and What Brings It Back?**

CS 260D project summary · Ruibo Sun, Yidian Chen, Jingyu Huang · github.com/martinjingyu/cs260d-kd-coreset

**Why this project**

Pruning is how companies shrink their language models. Meta cut Llama 3.2 3B out of Llama 3.1 8B, NVIDIA built its Minitron models the same way, and Mistral made its Ministral 3 models by pruning its 24B Mistral Small. Yet papers usually report the damage as a single number, perplexity or an average benchmark score. That hides the interesting part: a pruned model can still write fluent English and fail every math problem. We want to know what breaks first, and what it takes to bring it back.

**What we do**

We take six open chat models, Qwen3 (1.7B and 8B), Gemma 4 (E2B and E4B) and Ministral 3 (3B and 8B), and prune each one three ways: removing whole layers, thinning every layer, and the 2:4 sparsity pattern that GPUs can run faster. Every pruned version then takes the same 1,000-question exam, from easy to hard, covering knowledge, reasoning, language, math, arithmetic, coding and following instructions. The result is a damage map: for each model and each amount of pruning, which skills survive and which collapse.

Then we try to repair them. The original model answers about 20,000 training questions once, and we keep its answers. The pruned model studies those answers with LoRA, a lightweight form of fine-tuning, so a single RTX 4090 is enough even for the 8B models. The data question is where the course comes in. With a budget of 1,000 to 16,000 examples, should we spread them evenly across skills, or spend them where the damage map says the model is most broken? We compare four ways of choosing, including a coverage-based selection method from class, and track how each skill recovers as the budget grows. NVIDIA's and Mistral's own pruned models serve as industrial reference points. In parallel, Yidian Chen asks the same questions for vision: does pruning the language model hurt seeing more than reading?

**What we have learned so far**

The biggest surprise came from the sample text that pruning methods use to decide what to cut. The standard choice is generic web text, and for chat models it is a poor one. When we removed 20% of Qwen3-1.7B this way, it lost almost everything its chat training had taught it. Deciding on chat conversations instead, at exactly the same size, kept most of it:

| Share of answers kept | Knowledge | Math | Coding | Following instructions |
|---|---|---|---|---|
| Pruned using web text | 24% | 4% | 0% | 14% |
| Pruned using chat conversations | 72% | 66% | 20% | 59% |

The knowledge itself was mostly still there: graded on the wording of the answers rather than the letter choice, the web-text version keeps more than half of it. What got cut was the ability to answer in the expected format. Perplexity, the usual yardstick, rated the broken model as slightly better.

Three more early lessons. Removing layers hurts more than thinning them. On Qwen3-1.7B, removing 10% of the weights as whole layers keeps 44% of its right answers, while thinning by 20% keeps 60%. Even after NVIDIA's large-scale retraining, their layer-pruned 4B model keeps 36% of its parent's right math answers, the thinned one 65%. A first repair run shows what LoRA fixes easily: on a collapsed version of Qwen3-1.7B (20% of its layers removed), training on 189 of the original model's answers doubled its score, from 17% to 33% of questions (the unpruned model gets 78%). Most of the gain came on open-ended questions, where the model relearned the expected answer format; multiple-choice knowledge stayed close to chance. And in a pilot on a small model, repairing with the right 6% of the data came close to using all of it.

**What is next**

The damage map for all six models is finished. From December 3 to 9 we generate the teacher answers and run the repair experiments, two pruned versions per model at three data budgets, with the 8B runs on the school cluster. December 10 and 11 go to the recovery curves and the final report. If LoRA cannot repair heavy pruning, that limit is a finding in its own right.
