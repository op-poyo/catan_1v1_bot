# AlphaZero-style experiments (CPU, 8 cores)

All numbers are win rates against the overnight champion heuristic, 400 seat-swapped games, 95% intervals.
Code: `catan1v1/rl/alphazero.py`. Run 2 log: `run2.log`.

## Training runs

| Run | Start | Last eval | Outcome |
|---|---|---|---|
| 1: network copied from champion, learned value | az(32) 21.2% | 15.0% after 4 iters | stopped: value head memorised few-thousand-game buffer |
| 2: value pre-trained on 60k champion games, heuristic leaf blend decaying 1.0→0 | policy 26.2% (22.2–30.8), az(32) 38.5% (33.9–43.4) | policy 16.5% (13.2–20.5), az(32) 27.0% (22.9–31.6) at iter 5 | stopped at iter 7: search targets weaker than champion, policy drifted down |

## Leaf-evaluation diagnostics (copied network as prior)

| Leaf evaluation | 32 sims | 64 sims | 96 sims |
|---|---|---|---|
| Hand-written win formula | 38.5% | | 37.2% |
| Learned value | 31.5% | | 34.8% |
| 50/50 blend | 30.8% | | |
| Champion rollout, 2 turns | 37.2% | 44.0% | |
| Champion rollout, 4 turns | 33.5% | | |

No configuration reached 50% against the champion, so its search could not produce training targets better
than the champion itself. Every published strong 1v1 bot trains a strong network first (PPO self-play over
hundreds of millions of decisions) and adds search afterwards; see `results/jvstokes/README.md` for the
external benchmark that now guides this work.
