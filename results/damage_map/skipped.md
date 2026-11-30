# Settings not evaluated

A lower level of the same method had collapsed (mean kept over the 7 capabilities < 0.3), so higher levels were skipped (`scripts/run_damage_map.py`).

| model | setting | reason |
|---|---|---|
| Qwen3-1.7B | depth_0.3 | depth collapsed at 20% (mean kept 0.21) |
| gemma-4-E2B | depth_0.3 | depth collapsed at 20% (mean kept 0.20) |
| Ministral-3-3B | depth_0.3 | depth collapsed at 20% (mean kept 0.23) |
