# Damage map (dense vs. pruned, 680-question suite)

Axes: Knowledge (STEM) (47), Knowledge (humanities & social) (73), Science reasoning (100), Commonsense (50), Pronoun resolution (50), Math word problems (100), Arithmetic (60), Multi-digit arithmetic (40), Coding (100), Instruction following (60). Numbers are accuracy; `ret` rows are pruned / dense. Width and depth remove the given fraction of decoder-block parameters; 2:4 zeroes 50% of block weights.

## Qwen3-1.7B

| config | Knowledge (STEM) | Knowledge (humanities & social) | Science reasoning | Commonsense | Pronoun resolution | Math word problems | Arithmetic | Multi-digit arithmetic | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.51 | 0.75 | 0.83 | 0.60 | 0.70 | 0.78 | 0.88 | 0.15 | 0.51 | 0.58 | 0.630 |

## Qwen3-8B

| config | Knowledge (STEM) | Knowledge (humanities & social) | Science reasoning | Commonsense | Pronoun resolution | Math word problems | Arithmetic | Multi-digit arithmetic | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.72 | 0.82 | 0.91 | 0.70 | 0.76 | 0.85 | 0.83 | 0.30 | 0.78 | 0.70 | 0.738 |

## gemma-4-E2B

| config | Knowledge (STEM) | Knowledge (humanities & social) | Science reasoning | Commonsense | Pronoun resolution | Math word problems | Arithmetic | Multi-digit arithmetic | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.60 | 0.68 | 0.83 | 0.54 | 0.58 | 0.83 | 1.00 | 0.30 | 0.61 | 0.72 | 0.669 |

## gemma-4-E4B

| config | Knowledge (STEM) | Knowledge (humanities & social) | Science reasoning | Commonsense | Pronoun resolution | Math word problems | Arithmetic | Multi-digit arithmetic | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.81 | 0.79 | 0.90 | 0.60 | 0.64 | 0.91 | 0.98 | 0.30 | 0.74 | 0.80 | 0.748 |

## Ministral-3-3B

| config | Knowledge (STEM) | Knowledge (humanities & social) | Science reasoning | Commonsense | Pronoun resolution | Math word problems | Arithmetic | Multi-digit arithmetic | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.68 | 0.77 | 0.90 | 0.78 | 0.76 | 0.86 | 0.67 | 0.10 | 0.69 | 0.45 | 0.665 |

## Ministral-3-8B

| config | Knowledge (STEM) | Knowledge (humanities & social) | Science reasoning | Commonsense | Pronoun resolution | Math word problems | Arithmetic | Multi-digit arithmetic | Coding | Instruction following | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0.66 | 0.82 | 0.92 | 0.82 | 0.86 | 0.93 | 0.93 | 0.23 | 0.70 | 0.57 | 0.744 |
