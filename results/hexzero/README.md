# hexzero: board-graph network vs jvstokes

A fresh-weight graph network (corners, roads and tiles exchanging messages; same layout as jvstokes's HexNet, trained only by us).
First it copies the champion heuristic (BC). Then PPO runs in jvstokes's engine against: self 45%, older copies 30%, champion 10%, jvstokes network 15%.
Rules: Colonist 1v1, no player trades, friendly robber. Every eval is 1,000 greedy games with alternating seats. The 95% CI is Wilson.

Reproduce: `python -m catan1v1.rl.hexzero bc ...`, then `python -m catan1v1.rl.hexzero ppo --init models/hex_bc.pt --out models/hex.pt --hours 20 --seed 1`.
Eval: `python -m catan1v1.rl.hexzero eval --model models/hex_uN.pt --opp champ,jv [--search 3,16,10]`.

## PPO checkpoints (log: results/gpu/hex_ppo3.log)

```
eval upd 50: vs champion 58.6% (55.5-61.6, n=1000; first 62% second 55%) | vs jvstokes 11.2% (9.4-13.3, n=1000; first 13% second 9%)
eval upd 100: vs champion 63.6% (60.6-66.5, n=1000; first 67% second 60%) | vs jvstokes 14.8% (12.7-17.1, n=1000; first 17% second 13%)
eval upd 150: vs champion 73.0% (70.2-75.7, n=1000; first 77% second 69%) | vs jvstokes 19.7% (17.4-22.3, n=1000; first 25% second 15%)
eval upd 200: vs champion 75.3% (72.5-77.9, n=1000; first 78% second 72%) | vs jvstokes 20.1% (17.7-22.7, n=1000; first 22% second 18%)
eval upd 250: vs champion 77.7% (75.0-80.2, n=1000; first 80% second 75%) | vs jvstokes 20.8% (18.4-23.4, n=1000; first 24% second 17%)
eval upd 300: vs champion 77.7% (75.0-80.2, n=1000; first 80% second 76%) | vs jvstokes 23.1% (20.6-25.8, n=1000; first 26% second 20%)
eval upd 350: vs champion 77.8% (75.1-80.3, n=1000; first 78% second 77%) | vs jvstokes 23.4% (20.9-26.1, n=1000; first 29% second 18%)
eval upd 400: vs champion 78.9% (76.3-81.3, n=1000; first 80% second 77%) | vs jvstokes 25.9% (23.3-28.7, n=1000; first 31% second 21%)
eval upd 450: vs champion 82.0% (79.5-84.3, n=1000; first 85% second 79%) | vs jvstokes 26.3% (23.7-29.1, n=1000; first 33% second 20%)
eval upd 500: vs champion 81.9% (79.4-84.2, n=1000; first 84% second 80%) | vs jvstokes 25.8% (23.2-28.6, n=1000; first 29% second 23%)
eval upd 550: vs champion 79.0% (76.4-81.4, n=1000; first 80% second 78%) | vs jvstokes 27.0% (24.3-29.8, n=1000; first 31% second 23%)
eval upd 600: vs champion 81.0% (78.5-83.3, n=1000; first 81% second 81%) | vs jvstokes 28.5% (25.8-31.4, n=1000; first 32% second 25%)
eval upd 650: vs champion 83.4% (81.0-85.6, n=1000; first 86% second 81%) | vs jvstokes 26.8% (24.1-29.6, n=1000; first 30% second 23%)
eval upd 700: vs champion 85.1% (82.8-87.2, n=1000; first 87% second 83%) | vs jvstokes 26.5% (23.9-29.3, n=1000; first 31% second 22%)
eval upd 750: vs champion 80.7% (78.1-83.0, n=1000; first 85% second 77%) | vs jvstokes 27.8% (25.1-30.7, n=1000; first 30% second 25%)
eval upd 800: vs champion 81.5% (79.0-83.8, n=1000; first 83% second 80%) | vs jvstokes 32.1% (29.3-35.1, n=1000; first 33% second 31%)
eval upd 850: vs champion 83.9% (81.5-86.0, n=1000; first 86% second 82%) | vs jvstokes 28.2% (25.5-31.1, n=1000; first 31% second 26%)
eval upd 900: vs champion 83.5% (81.1-85.7, n=1000; first 85% second 82%) | vs jvstokes 28.3% (25.6-31.2, n=1000; first 33% second 24%)
eval upd 950: vs champion 81.7% (79.2-84.0, n=1000; first 83% second 80%) | vs jvstokes 26.8% (24.1-29.6, n=1000; first 28% second 26%)
eval upd 1000: vs champion 82.5% (80.0-84.7, n=1000; first 86% second 79%) | vs jvstokes 27.9% (25.2-30.8, n=1000; first 31% second 25%)
eval upd 1050: vs champion 82.5% (80.0-84.7, n=1000; first 84% second 81%) | vs jvstokes 29.8% (27.0-32.7, n=1000; first 32% second 28%)
eval upd 1100: vs champion 84.3% (81.9-86.4, n=1000; first 85% second 83%) | vs jvstokes 30.9% (28.1-33.8, n=1000; first 32% second 29%)
eval upd 1150: vs champion 84.4% (82.0-86.5, n=1000; first 86% second 83%) | vs jvstokes 33.7% (30.8-36.7, n=1000; first 36% second 31%)
eval upd 1200: vs champion 83.0% (80.5-85.2, n=1000; first 85% second 81%) | vs jvstokes 30.6% (27.8-33.5, n=1000; first 33% second 29%)
eval upd 1250: vs champion 82.4% (79.9-84.6, n=1000; first 85% second 80%) | vs jvstokes 32.2% (29.4-35.2, n=1000; first 33% second 31%)
eval upd 1300: vs champion 84.7% (82.3-86.8, n=1000; first 84% second 85%) | vs jvstokes 31.9% (29.1-34.9, n=1000; first 38% second 26%)
eval upd 1350: vs champion 83.5% (81.1-85.7, n=1000; first 86% second 81%) | vs jvstokes 32.1% (29.3-35.1, n=1000; first 36% second 28%)
eval upd 1400: vs champion 82.9% (80.4-85.1, n=1000; first 85% second 81%) | vs jvstokes 33.1% (30.3-36.1, n=1000; first 39% second 27%)
eval upd 1450: vs champion 83.2% (80.8-85.4, n=1000; first 83% second 83%) | vs jvstokes 32.7% (29.9-35.7, n=1000; first 35% second 31%)
```

## Rollout search (top 3 moves x 16 determinized continuations x 10 net decisions)

| Net | Plain vs jvstokes | With search vs jvstokes (200 games) |
|---|---|---|
| hex_u300 | 23.1% | 28.0% (22.2-34.6; first 30% second 26%) |
