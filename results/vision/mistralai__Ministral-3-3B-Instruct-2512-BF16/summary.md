**mistralai/Ministral-3-3B-Instruct-2512-BF16**: accuracy, with the retained fraction of the dense score in parentheses.

| setting | block params (M) | WikiText ppl | POPE | MMBench | TextVQA | vision retained (mean) | text suite |
|---|---|---|---|---|---|---|---|
| dense | 3026.4 | 7.647 | 0.820 | 0.797 | 0.716 | 100% | 0.706 |
| width 20% | 2428.3 | 19.342 | 0.810 (99%) | 0.733 (92%) | 0.539 (75%) | 89% | n/a |
| width 30% | 2121.6 | 29.782 | 0.767 (94%) | 0.623 (78%) | 0.351 (49%) | 74% | n/a |
| width 40% | 1814.9 | 81.353 | 0.553 (67%) | 0.487 (61%) | 0.176 (25%) | 51% | n/a |
| depth 10% | 2677.2 | 9.969 | 0.607 (74%) | 0.517 (65%) | 0.318 (44%) | 61% | n/a |
| depth 20% | 2328.0 | 17.322 | 0.527 (64%) | 0.267 (33%) | 0.109 (15%) | 38% | n/a |
| depth 30% | 2095.2 | 36.955 | 0.507 (62%) | 0.240 (30%) | 0.019 (3%) | 32% | n/a |
| 2:4 | 3026.4 | 149.701 | 0.637 (78%) | 0.240 (30%) | 0.004 (1%) | 36% | n/a |

300 questions per task, float16 on a Kaggle T4, images up to 1024 px, chat calibration (pruning re-run on Kaggle with the group's code; dense perplexity 7.647 vs. 7.648 on the 4090). Chance level: POPE 50%, MMBench 25% (2-4 options), TextVQA 0%. Retained fractions are not chance-corrected, as in the text damage map; a POPE score near 0.5 means the model no longer looks at the image. Text-suite numbers for the chat-calibrated Ministral 3B runs are not in results/eval/ yet.

Answers in the expected format (share of questions whose top next token is an answer option):

| setting | POPE | MMBench |
|---|---|---|
| dense | 100% | 100% |
| width 20% | 99% | 95% |
| width 30% | 91% | 50% |
| width 40% | 60% | 52% |
| depth 10% | 100% | 0% |
| depth 20% | 100% | 1% |
| depth 30% | 0% | 2% |
| 2:4 | 47% | 25% |

Per-question records for every setting are in the output of the Kaggle notebook (scripts/vision_damage_map_kaggle.ipynb, run 2026-11-30, 3.7 h on 2x T4). Figures: vision_retained_by_task.png, ppl_vs_vision.png (made from results_summary.json).
