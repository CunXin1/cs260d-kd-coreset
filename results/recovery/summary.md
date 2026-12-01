# Recovery results

Mean kept over the 7 capabilities before and after recovery, and the recovered fraction of the lost ground per capability.

| model | setting | rule | budget | kept before | kept after | knowledge | reasoning | language | math | calculation | code | instruction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | width_0.3 | proportional | 1000 | 0.73 | 0.74 | 0.03 | 0.18 | 0.15 | 0.00 | 0.11 | 0.09 | -0.25 |
| Qwen3-8B | width_0.3 | proportional | 4000 | 0.73 | 0.76 | 0.17 | 0.18 | 0.15 | 0.33 | 0.11 | 0.07 | -0.17 |

## Recovery laws

Least-squares fit recovered = a + b · log2(budget) on the budget sweep; b is the gain per doubling of the recovery data.

| model | setting | knowledge | reasoning | language | math | calculation | code | instruction |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | width_0.3 | +0.067 | -0.000 | -0.000 | +0.167 | -0.000 | -0.011 | +0.042 |
