# Industrial pruning vs. ours

kept: of the questions the parent answers correctly, the share the child still answers correctly. Industrial children were retrained after pruning; ours are before recovery.

| child | parent | how it was made | size vs. parent | mean kept | knowledge | reasoning | language | math | calculation | code | instruction |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-Minitron-4B-Width-Base | Llama-3.1-8B | NVIDIA, width pruning + distillation | 55% | 0.72 | 0.80 | 0.88 | 0.89 | 0.65 | 0.79 | 0.68 | 0.33 |
| Llama-3.1-Minitron-4B-Depth-Base | Llama-3.1-8B | NVIDIA, depth pruning + distillation | 53% | 0.61 | 0.78 | 0.90 | 0.88 | 0.36 | 0.31 | 0.47 | 0.53 |
| Ministral-3-8B-Instruct-2512-BF16 | Mistral-Small-3.1-24B-Instruct-2503 | Mistral, cascade pruning + distillation | 35% | 0.90 | 0.90 | 0.95 | 0.88 | 0.96 | 0.91 | 0.89 | 0.80 |
| Ministral-3-3B-Instruct-2512-BF16 | Mistral-Small-3.1-24B-Instruct-2503 | Mistral, cascade pruning + distillation | 15% | 0.81 | 0.81 | 0.93 | 0.84 | 0.90 | 0.69 | 0.86 | 0.65 |
| ours: width_0.2 | Ministral-3-8B-Instruct-2512-BF16 | our pruning, no recovery yet |  | 0.77 | 0.82 | 0.89 | 0.83 | 0.81 | 0.88 | 0.56 | 0.58 |
| ours: width_0.3 | Ministral-3-8B-Instruct-2512-BF16 | our pruning, no recovery yet |  | 0.61 | 0.65 | 0.77 | 0.68 | 0.69 | 0.77 | 0.19 | 0.49 |
| ours: depth_0.1 | Ministral-3-8B-Instruct-2512-BF16 | our pruning, no recovery yet |  | 0.71 | 0.76 | 0.83 | 0.90 | 0.85 | 0.62 | 0.62 | 0.42 |
| ours: depth_0.2 | Ministral-3-8B-Instruct-2512-BF16 | our pruning, no recovery yet |  | 0.43 | 0.59 | 0.73 | 0.74 | 0.27 | 0.12 | 0.19 | 0.38 |
| ours: 24 | Ministral-3-8B-Instruct-2512-BF16 | our pruning, no recovery yet |  | 0.33 | 0.52 | 0.53 | 0.60 | 0.17 | 0.08 | 0.16 | 0.27 |
