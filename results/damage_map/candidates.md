# Recovery candidates

Accuracy-first: the most compressed width or depth setting with mean kept >= 0.6. Speed-first: the best depth or 2:4 setting with mean kept >= 0.3. Mean kept = average over the 7 capabilities of the share of the dense model's correct answers that the pruned model still gets right.

| model | accuracy-first | mean kept | speed-first | mean kept |
|---|---|---|---|---|
| Qwen3-1.7B | width 20% | 0.60 | depth 10% | 0.44 |
| Qwen3-8B | width 30% | 0.73 | depth 10% | 0.75 |
| gemma-4-E2B | width 20% | 0.67 | depth 10% | 0.32 |
| gemma-4-E4B | width 20% | 0.74 | depth 10% | 0.58 |
| Ministral-3-3B | width 20% (no setting keeps 60%; best available) | 0.56 | depth 10% | 0.55 |
| Ministral-3-8B | width 30% | 0.61 | depth 10% | 0.71 |
