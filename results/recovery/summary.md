# Recovery results

Mean kept over the 7 capabilities before and after recovery, and the recovered fraction of the lost ground per capability.

| model | setting | rule | budget | kept before | kept after | knowledge | reasoning | language | math | calculation | code | instruction |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | depth_0.1 | proportional | 1000 | 0.44 | 0.64 | 0.26 | 0.48 | 0.26 | 0.55 | 0.09 | 0.32 | 0.44 |
| Qwen3-1.7B | depth_0.1 | proportional | 2000 | 0.44 | 0.65 | 0.33 | 0.38 | 0.34 | 0.62 | 0.00 | 0.39 | 0.44 |
| Qwen3-1.7B | depth_0.1 | proportional | 4000 | 0.44 | 0.65 | 0.33 | 0.48 | 0.26 | 0.59 | -0.02 | 0.45 | 0.44 |
| Qwen3-1.7B | width_0.2 | proportional | 1000 | 0.61 | 0.66 | -0.11 | 0.21 | -0.10 | -0.05 | 0.71 | 0.07 | -0.06 |
| Qwen3-1.7B | width_0.2 | proportional | 2000 | 0.61 | 0.69 | -0.11 | 0.17 | -0.03 | 0.36 | 0.55 | 0.21 | 0.11 |
| Qwen3-1.7B | width_0.2 | proportional | 4000 | 0.61 | 0.70 | 0.08 | 0.24 | -0.13 | 0.36 | 0.66 | 0.23 | -0.06 |
| Qwen3-8B | depth_0.1 | proportional | 1000 | 0.75 | 0.80 | 0.18 | 0.25 | 0.26 | 0.13 | 0.30 | 0.11 | 0.27 |
| Qwen3-8B | depth_0.1 | proportional | 2000 | 0.75 | 0.80 | 0.43 | 0.42 | 0.21 | 0.13 | 0.19 | 0.28 | 0.00 |
| Qwen3-8B | depth_0.1 | proportional | 4000 | 0.75 | 0.84 | 0.25 | 0.42 | 0.26 | 0.40 | 0.30 | 0.33 | 0.53 |
| Qwen3-8B | width_0.2 | proportional | 4000 | 0.83 | 0.85 | 0.11 | 0.30 | 0.50 | 0.17 | 0.00 | 0.00 | -0.11 |
| Qwen3-8B | width_0.3 | proportional | 1000 | 0.73 | 0.74 | 0.03 | 0.18 | 0.15 | 0.00 | 0.11 | 0.09 | -0.25 |
| Qwen3-8B | width_0.3 | proportional | 2000 | 0.73 | 0.75 | 0.10 | 0.14 | 0.24 | 0.08 | 0.33 | 0.11 | -0.42 |
| Qwen3-8B | width_0.3 | proportional | 4000 | 0.73 | 0.76 | 0.17 | 0.18 | 0.15 | 0.33 | 0.11 | 0.07 | -0.17 |
| gemma-4-E2B | depth_0.1 | proportional | 1000 | 0.32 | 0.61 | 0.28 | 0.57 | 0.40 | 0.60 | 0.23 | 0.50 | 0.32 |
| gemma-4-E2B | depth_0.1 | proportional | 2000 | 0.32 | 0.65 | 0.36 | 0.57 | 0.44 | 0.63 | 0.33 | 0.56 | 0.47 |
| gemma-4-E2B | depth_0.1 | proportional | 4000 | 0.32 | 0.65 | 0.36 | 0.62 | 0.37 | 0.64 | 0.36 | 0.52 | 0.39 |
| gemma-4-E2B | width_0.2 | proportional | 1000 | 0.67 | 0.73 | 0.14 | 0.24 | 0.23 | 0.24 | 0.05 | 0.18 | 0.09 |
| gemma-4-E2B | width_0.2 | proportional | 2000 | 0.67 | 0.73 | 0.18 | 0.09 | 0.14 | 0.35 | 0.16 | 0.18 | 0.14 |
| gemma-4-E2B | width_0.2 | proportional | 4000 | 0.67 | 0.76 | 0.23 | 0.18 | 0.26 | 0.24 | 0.00 | 0.26 | 0.50 |
| gemma-4-E4B | depth_0.1 | proportional | 1000 | 0.58 | 0.78 | 0.43 | 0.37 | 0.23 | 0.73 | 0.29 | 0.56 | 0.47 |
| gemma-4-E4B | depth_0.1 | proportional | 2000 | 0.58 | 0.78 | 0.46 | 0.43 | 0.13 | 0.75 | 0.31 | 0.65 | 0.30 |
| gemma-4-E4B | depth_0.1 | proportional | 4000 | 0.58 | 0.80 | 0.42 | 0.43 | 0.43 | 0.81 | 0.31 | 0.58 | 0.47 |
| gemma-4-E4B | width_0.3 | proportional | 1000 | 0.59 | 0.67 | 0.25 | 0.17 | 0.16 | 0.48 | -0.20 | 0.23 | 0.15 |
| gemma-4-E4B | width_0.3 | proportional | 2000 | 0.59 | 0.67 | 0.25 | 0.15 | 0.26 | 0.58 | 0.00 | 0.25 | -0.19 |
| gemma-4-E4B | width_0.3 | proportional | 4000 | 0.59 | 0.72 | 0.27 | 0.15 | 0.22 | 0.61 | 0.05 | 0.40 | 0.26 |
| Ministral-3-3B | depth_0.1 | proportional | 1000 | 0.55 | 0.73 | 0.14 | 0.15 | 0.17 | 0.64 | 0.86 | 0.34 | 0.09 |
| Ministral-3-3B | depth_0.1 | proportional | 2000 | 0.55 | 0.73 | 0.08 | 0.27 | 0.17 | 0.57 | 0.80 | 0.27 | 0.27 |
| Ministral-3-3B | depth_0.1 | proportional | 4000 | 0.55 | 0.76 | 0.14 | 0.22 | 0.13 | 0.64 | 0.94 | 0.32 | 0.36 |
| Ministral-3-3B | width_0.2 | proportional | 1000 | 0.56 | 0.63 | 0.28 | 0.14 | 0.00 | 0.43 | 0.17 | -0.04 | 0.19 |
| Ministral-3-3B | width_0.2 | proportional | 2000 | 0.56 | 0.66 | 0.32 | 0.14 | 0.17 | 0.60 | 0.10 | 0.08 | 0.24 |
| Ministral-3-3B | width_0.2 | proportional | 4000 | 0.56 | 0.68 | 0.26 | 0.23 | 0.21 | 0.37 | 0.48 | 0.12 | 0.29 |
| Ministral-3-8B | depth_0.1 | proportional | 1000 | 0.71 | 0.78 | 0.27 | 0.08 | 0.19 | -0.14 | 0.45 | 0.04 | 0.35 |
| Ministral-3-8B | depth_0.1 | proportional | 2000 | 0.71 | 0.80 | 0.22 | 0.20 | 0.31 | 0.14 | 0.60 | 0.27 | 0.23 |
| Ministral-3-8B | depth_0.1 | proportional | 4000 | 0.71 | 0.79 | 0.19 | 0.28 | 0.12 | 0.00 | 0.62 | 0.04 | 0.27 |
| Ministral-3-8B | width_0.3 | proportional | 1000 | 0.61 | 0.68 | 0.05 | 0.21 | 0.20 | 0.28 | 0.17 | 0.24 | 0.09 |
| Ministral-3-8B | width_0.3 | proportional | 2000 | 0.61 | 0.66 | 0.04 | 0.21 | 0.22 | 0.21 | -0.04 | 0.33 | -0.13 |
| Ministral-3-8B | width_0.3 | proportional | 4000 | 0.61 | 0.69 | 0.11 | 0.26 | 0.16 | 0.41 | 0.21 | 0.29 | 0.09 |

## Recovery laws

Least-squares fit recovered = a + b · log2(budget) on the budget sweep; b is the gain per doubling of the recovery data.

| model | setting | knowledge | reasoning | language | math | calculation | code | instruction |
|---|---|---|---|---|---|---|---|---|
| Ministral-3-3B | depth_0.1 | +0.000 | +0.037 | -0.022 | +0.000 | +0.041 | -0.012 | +0.136 |
| Ministral-3-3B | width_0.2 | -0.009 | +0.043 | +0.104 | -0.029 | +0.155 | +0.078 | +0.048 |
| Ministral-3-8B | depth_0.1 | -0.041 | +0.100 | -0.031 | +0.071 | +0.088 | -0.000 | -0.038 |
| Ministral-3-8B | width_0.3 | +0.027 | +0.029 | -0.020 | +0.069 | +0.021 | +0.027 | +0.000 |
| Qwen3-1.7B | depth_0.1 | +0.037 | +0.000 | -0.000 | +0.017 | -0.053 | +0.066 | +0.000 |
| Qwen3-1.7B | width_0.2 | +0.097 | +0.017 | -0.017 | +0.205 | -0.026 | +0.081 | -0.000 |
| Qwen3-8B | depth_0.1 | +0.036 | +0.083 | +0.000 | +0.133 | +0.000 | +0.111 | +0.133 |
| Qwen3-8B | width_0.3 | +0.067 | +0.000 | -0.000 | +0.167 | -0.000 | -0.011 | +0.042 |
| gemma-4-E2B | depth_0.1 | +0.038 | +0.024 | -0.012 | +0.021 | +0.066 | +0.009 | +0.039 |
| gemma-4-E2B | width_0.2 | +0.045 | -0.029 | +0.012 | -0.000 | -0.026 | +0.044 | +0.205 |
| gemma-4-E4B | depth_0.1 | -0.007 | +0.033 | +0.100 | +0.042 | +0.010 | +0.010 | +0.000 |
| gemma-4-E4B | width_0.3 | +0.014 | -0.013 | +0.034 | +0.065 | +0.125 | +0.088 | +0.056 |
