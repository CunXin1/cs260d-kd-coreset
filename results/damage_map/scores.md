# Damage map (dense vs. pruned, 1000-question suite)

Axes: Knowledge (210, chance 0.25), Reasoning (160, chance 0.25), Language (200, chance 0.38), Math (100, chance 0.00), Calculation (150, chance 0.00), Coding (100, chance 0.00), Instruction following (80, chance 0.00).

Numbers are accuracy. `kept` rows: of the items the dense model answers correctly, the fraction the pruned model still answers correctly (the damage measure). Width and depth remove the given fraction of decoder-block parameters; 2:4 zeroes 50% of block weights.

## Qwen3-1.7B

| config | Knowledge | Reasoning | Language | Math | Calculation | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|
| dense | 0.60 | 0.81 | 0.58 | 0.80 | 0.73 | 0.55 | 0.55 | 0.660 |
| width 20% | 0.22 | 0.27 | 0.56 | 0.03 | 0.02 | 0.00 | 0.10 | 0.170 |
| ↳ kept | 0.24 | 0.26 | 0.78 | 0.04 | 0.03 | 0.00 | 0.14 | 0.212 |
| width 30% | 0.22 | 0.26 | 0.49 | 0.02 | 0.00 | 0.00 | 0.06 | 0.151 |
| ↳ kept | 0.24 | 0.26 | 0.67 | 0.03 | 0.00 | 0.00 | 0.11 | 0.187 |
| depth 10% | 0.31 | 0.45 | 0.52 | 0.10 | 0.57 | 0.12 | 0.26 | 0.333 |
| ↳ kept | 0.36 | 0.51 | 0.78 | 0.11 | 0.71 | 0.20 | 0.36 | 0.433 |
| depth 20% | 0.23 | 0.27 | 0.46 | 0.01 | 0.02 | 0.01 | 0.06 | 0.152 |
| ↳ kept | 0.25 | 0.26 | 0.64 | 0.01 | 0.03 | 0.02 | 0.11 | 0.188 |
| 2:4 | 0.28 | 0.24 | 0.41 | 0.01 | 0.00 | 0.00 | 0.05 | 0.142 |
| ↳ kept | 0.29 | 0.26 | 0.50 | 0.01 | 0.00 | 0.00 | 0.09 | 0.165 |

Not evaluated (a lower level already collapsed): depth_0.3 (depth collapsed at 20% (mean kept 0.19)), width_0.4 (width collapsed at 20% (mean kept 0.21))

## Ministral-3-3B

| config | Knowledge | Reasoning | Language | Math | Calculation | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|
| dense | 0.70 | 0.89 | 0.73 | 0.88 | 0.51 | 0.69 | 0.44 | 0.693 |
| width 20% | 0.45 | 0.61 | 0.61 | 0.07 | 0.15 | 0.00 | 0.16 | 0.293 |
| ↳ kept | 0.56 | 0.66 | 0.78 | 0.07 | 0.23 | 0.00 | 0.31 | 0.374 |
| width 30% | 0.32 | 0.39 | 0.53 | 0.02 | 0.01 | 0.00 | 0.06 | 0.190 |
| ↳ kept | 0.36 | 0.40 | 0.65 | 0.02 | 0.03 | 0.00 | 0.11 | 0.224 |
| depth 10% | 0.50 | 0.64 | 0.65 | 0.36 | 0.43 | 0.18 | 0.23 | 0.426 |
| ↳ kept | 0.61 | 0.69 | 0.84 | 0.39 | 0.60 | 0.26 | 0.43 | 0.546 |
| depth 20% | 0.31 | 0.21 | 0.54 | 0.02 | 0.07 | 0.04 | 0.05 | 0.177 |
| ↳ kept | 0.35 | 0.23 | 0.64 | 0.02 | 0.12 | 0.06 | 0.09 | 0.215 |
| 2:4 | 0.21 | 0.30 | 0.40 | 0.02 | 0.01 | 0.00 | 0.12 | 0.153 |
| ↳ kept | 0.23 | 0.30 | 0.42 | 0.02 | 0.01 | 0.00 | 0.23 | 0.174 |

Not evaluated (a lower level already collapsed): depth_0.3 (depth collapsed at 20% (mean kept 0.22)), width_0.4 (width collapsed at 30% (mean kept 0.22))
