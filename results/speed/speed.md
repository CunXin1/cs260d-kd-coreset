# Speed and memory

Prefill of 512 tokens, greedy decoding of 128 tokens, batch 1, best of 3.

| model | setting | prefill (s) | decode (tok/s) | speed-up | peak memory (GB) | block params (M) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | dense | 0.020 | 52.7 | 1.00x | 3.6 | 1409 |
| Qwen3-1.7B | width_0.2 | 0.022 | 50.5 | 0.96x | 3.0 | 1123 |
| Qwen3-1.7B | width_0.3 | 0.021 | 50.2 | 0.95x | 2.8 | 991 |
| Qwen3-1.7B | width_0.4 | 0.020 | 51.7 | 0.98x | 2.5 | 848 |
| Qwen3-1.7B | depth_0.1 | 0.017 | 57.5 | 1.09x | 3.3 | 1258 |
| Qwen3-1.7B | depth_0.2 | 0.015 | 66.9 | 1.27x | 3.0 | 1107 |
| Qwen3-1.7B | depth_0.3 | 0.015 | 77.6 | 1.47x | 2.7 | 956 |
| Qwen3-1.7B | 24 | 0.020 | 52.9 | 1.00x | 3.6 | 1409 |
| Qwen3-1.7B | 24_accelerated | 0.020 | 53.7 | 1.02x | 3.6 | 1409 |
| Qwen3-8B | dense | 0.060 | 40.1 | 1.00x | 16.6 | 6946 |
| Qwen3-8B | width_0.2 | 0.051 | 41.7 | 1.04x | 13.8 | 5559 |
| Qwen3-8B | width_0.3 | 0.047 | 40.5 | 1.01x | 12.4 | 4851 |
| Qwen3-8B | width_0.4 | 0.042 | 40.2 | 1.00x | 11.0 | 4172 |
| Qwen3-8B | depth_0.1 | 0.053 | 44.7 | 1.11x | 15.0 | 6174 |
| Qwen3-8B | depth_0.2 | 0.047 | 50.0 | 1.25x | 13.5 | 5402 |
| Qwen3-8B | depth_0.3 | 0.043 | 55.7 | 1.39x | 12.3 | 4824 |
| Qwen3-8B | 24 | 0.060 | 39.9 | 1.00x | 16.6 | 6946 |
| Qwen3-8B | 24_accelerated | 0.060 | 39.8 | 0.99x | 16.6 | 6946 |
| gemma-4-E2B-it | dense | 0.042 | 28.0 | 1.00x | 10.8 | 1863 |
| gemma-4-E2B-it | width_0.2 | 0.041 | 27.8 | 0.99x | 10.0 | 1490 |
| gemma-4-E2B-it | width_0.3 | 0.040 | 27.9 | 1.00x | 9.6 | 1306 |
| gemma-4-E2B-it | width_0.4 | 0.041 | 27.7 | 0.99x | 9.3 | 1117 |
| gemma-4-E2B-it | depth_0.1 | 0.036 | 32.1 | 1.15x | 10.3 | 1664 |
| gemma-4-E2B-it | depth_0.2 | 0.033 | 34.9 | 1.25x | 10.0 | 1472 |
| gemma-4-E2B-it | depth_0.3 | 0.031 | 38.2 | 1.36x | 9.6 | 1302 |
| gemma-4-E2B-it | 24 | 0.039 | 28.2 | 1.01x | 10.8 | 1863 |
| gemma-4-E2B-it | 24_accelerated | 0.039 | 28.2 | 1.01x | 10.8 | 1863 |
| gemma-4-E4B-it | dense | 0.056 | 22.2 | 1.00x | 16.4 | 3946 |
| gemma-4-E4B-it | width_0.2 | 0.052 | 22.3 | 1.00x | 14.8 | 3162 |
| gemma-4-E4B-it | width_0.3 | 0.055 | 21.7 | 0.98x | 14.1 | 2769 |
| gemma-4-E4B-it | width_0.4 | 0.057 | 21.8 | 0.98x | 13.3 | 2377 |
| gemma-4-E4B-it | depth_0.1 | 0.052 | 24.4 | 1.10x | 15.5 | 3488 |
| gemma-4-E4B-it | depth_0.2 | 0.046 | 26.8 | 1.21x | 14.8 | 3113 |
| gemma-4-E4B-it | depth_0.3 | 0.043 | 30.3 | 1.36x | 14.0 | 2746 |
| gemma-4-E4B-it | 24 | 0.058 | 21.9 | 0.99x | 16.4 | 3946 |
| gemma-4-E4B-it | 24_accelerated | 0.059 | 21.9 | 0.99x | 16.4 | 3946 |
| Ministral-3-3B-Instruct-2512-BF16 | dense | 0.031 | 60.0 | 1.00x | 7.8 | 3026 |
| Ministral-3-3B-Instruct-2512-BF16 | width_0.2 | 0.026 | 61.1 | 1.02x | 6.7 | 2428 |
| Ministral-3-3B-Instruct-2512-BF16 | width_0.3 | 0.025 | 61.0 | 1.02x | 6.0 | 2122 |
| Ministral-3-3B-Instruct-2512-BF16 | width_0.4 | 0.023 | 59.3 | 0.99x | 5.4 | 1815 |
| Ministral-3-3B-Instruct-2512-BF16 | depth_0.1 | 0.028 | 70.2 | 1.17x | 7.2 | 2677 |
| Ministral-3-3B-Instruct-2512-BF16 | depth_0.2 | 0.024 | 75.0 | 1.25x | 6.5 | 2328 |
| Ministral-3-3B-Instruct-2512-BF16 | depth_0.3 | 0.023 | 79.5 | 1.32x | 6.0 | 2095 |
| Ministral-3-3B-Instruct-2512-BF16 | 24 | 0.030 | 63.6 | 1.06x | 7.8 | 3026 |
| Ministral-3-3B-Instruct-2512-BF16 | 24_accelerated | 0.031 | 61.1 | 1.02x | 7.8 | 3026 |
| Ministral-3-8B-Instruct-2512-BF16 | dense | 0.062 | 40.2 | 1.00x | 18.0 | 7416 |
| Ministral-3-8B-Instruct-2512-BF16 | width_0.2 | 0.052 | 45.3 | 1.13x | 15.0 | 5945 |
| Ministral-3-8B-Instruct-2512-BF16 | width_0.3 | 0.048 | 45.2 | 1.12x | 13.6 | 5197 |
| Ministral-3-8B-Instruct-2512-BF16 | width_0.4 | 0.042 | 47.2 | 1.17x | 12.1 | 4448 |
| Ministral-3-8B-Instruct-2512-BF16 | depth_0.1 | 0.056 | 44.2 | 1.10x | 16.2 | 6543 |
| Ministral-3-8B-Instruct-2512-BF16 | depth_0.2 | 0.049 | 49.8 | 1.24x | 14.9 | 5889 |
| Ministral-3-8B-Instruct-2512-BF16 | depth_0.3 | 0.042 | 57.8 | 1.44x | 13.2 | 5017 |
| Ministral-3-8B-Instruct-2512-BF16 | 24 | 0.061 | 38.0 | 0.95x | 18.0 | 7416 |
| Ministral-3-8B-Instruct-2512-BF16 | 24_accelerated | 0.061 | 40.0 | 1.00x | 18.0 | 7416 |
