# Benchmark against jvstokes/catan

Target: our bot wins at least 70 of 100 games against [jvstokes/catan](https://github.com/jvstokes/catan)
(released `weights/catan.safetensors`, iteration 200, 487k parameters; repo commit `8ae3cfc`).

## Method

- Games are refereed by jvstokes's C++ engine, so its rules apply: 15 VP, discard above 9, friendly robber
  below 3 public VP (protecting the mover too), balanced dice, no player trades, and no bank trade that gives
  a resource received from the bank the same turn.
- On our turns `catan1v1/external/jvstokes.py` converts the engine state into our `GameState`, resamples the
  opponent's hidden dev cards and the deck order, and maps our bot's action back to the 249-action space.
- Checks: over 11,438 states from 60 games our legal-action set matched jvstokes's exactly, and all 841
  checked dice rolls produced the same resources on our board (`tests/test_jvstokes.py`).
- Seats alternate and each engine seed is played from both seats. 95% Wilson intervals.
- Run: `PYTHONPATH=. ../jvstokes-catan/.venv/bin/python scripts/jv_match.py --ours champion --jv <spec> --games 200`.
  Per-game rows are in `games.jsonl`.

## Baseline (200 games each)

| Our bot | Opponent | Our wins | 95% CI |
|---|---|---|---|
| champion | jvstokes network, no search | 6.0% | 3.5–10.2% |
| heuristic | jvstokes network, no search | 4.0% | 2.0–7.7% |
| champion | jvstokes built-in `greedy` bot | 52.0% | 45.1–58.8% |
| champion | jvstokes built-in `devrush` bot | 80.0% | 73.9–85.0% |

jvstokes's network beat its own `greedy` bot 40/40. The full jvstokes player (`weights/policy.txt`, 2,048
searches per move) runs far slower on this 8-core CPU (over 9 minutes for under 30 moves) and is stronger again.
