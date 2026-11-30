# Settings not evaluated

A lower level of the same method had collapsed (mean kept over the 7 capabilities < 0.3), so higher levels were skipped (`scripts/run_damage_map.py`).

| model | setting | reason |
|---|---|---|
| Qwen3-1.7B | depth_0.3 | depth collapsed at 20% (mean kept 0.19) |
| Qwen3-1.7B | width_0.4 | width collapsed at 20% (mean kept 0.21) |
| Ministral-3-3B | depth_0.3 | depth collapsed at 20% (mean kept 0.22) |
| Ministral-3-3B | width_0.4 | width collapsed at 30% (mean kept 0.22) |
