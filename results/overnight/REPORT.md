# Overnight strategy search (C simulator)

About 158M simulated games in total.

## 1. Strategy archetypes vs a mixed pool (200,000 games per entry, ±0.2%)

Baseline (current heuristic): **53.1%**

| Strategy | lean 0.1 | lean 0.25 | lean 0.5 | lean 0.75 | lean 1 | lean 1.25 | best jitter |
|---|---|---|---|---|---|---|---|
| no_trade_hoarder | 53.0% | 52.9% | **55.5%** | 55.3% | 55.0% | 54.7% | 55.3% |
| dev_army | 53.5% | **54.9%** | 52.3% | 46.3% | 31.6% | 20.9% | 54.3% |
| diversity | 53.2% | **53.3%** | 53.0% | 52.2% | 51.4% | 48.9% | 53.2% |
| city_rush | **53.2%** | 49.0% | 41.9% | 36.3% | 31.2% | 25.2% | 51.8% |
| robber_aggro | **53.1%** | 53.1% | 52.9% | 52.9% | 52.9% | 52.9% | 53.1% |
| longest_road | **53.0%** | 50.4% | 46.5% | 41.1% | 32.6% | 16.4% | 51.4% |
| ows_dev | **52.9%** | 52.2% | 49.6% | 46.5% | 43.2% | 37.8% | 51.2% |
| wood_brick_expand | **52.7%** | 49.6% | 45.4% | 39.8% | 35.0% | 29.6% | 50.0% |
| port_trader | **52.6%** | 51.5% | 48.4% | 43.9% | 38.8% | 33.2% | 49.0% |

## 2. Round robin (37 entrants, 10,000 games per pair)

| Rank | Entrant | Avg score |
|---|---|---|
| 1 | no_trade_hoarder@0.25~j5 | 55.3% |
| 2 | no_trade_hoarder@1.0 | 54.9% |
| 3 | dev_army@0.25 | 54.8% |
| 4 | no_trade_hoarder@1.25 | 54.6% |
| 5 | no_trade_hoarder@0.5 | 54.5% |
| 6 | no_trade_hoarder@0.75 | 54.4% |
| 7 | dev_army@0.25~j5 | 53.9% |
| 8 | dev_army@0.1 | 53.1% |
| 9 | diversity@0.25~j4 | 52.9% |
| 10 | diversity@0.25~j3 | 52.9% |
| 11 | diversity@0.1 | 52.9% |
| 12 | robber_aggro@0.25~j0 | 52.8% |
| 13 | longest_road@0.1 | 52.8% |
| 14 | robber_aggro@0.1 | 52.7% |
| 15 | robber_aggro@0.25 | 52.6% |
| 16 | diversity@0.5 | 52.6% |
| 17 | diversity@0.25 | 52.6% |
| 18 | city_rush@0.1 | 52.5% |
| 19 | baseline | 52.5% |
| 20 | no_trade_hoarder@0.1 | 52.4% |
| 21 | robber_aggro@1.0 | 52.4% |
| 22 | robber_aggro@0.5 | 52.4% |
| 23 | no_trade_hoarder@0.25 | 52.4% |
| 24 | ows_dev@0.1 | 52.3% |
| 25 | robber_aggro@0.75 | 52.3% |
| 26 | robber_aggro@1.25 | 52.3% |
| 27 | wood_brick_expand@0.1 | 52.3% |
| 28 | robber_aggro@0.25~j5 | 52.1% |
| 29 | port_trader@0.1 | 51.9% |
| 30 | robber_aggro@0.25~j2 | 51.8% |
| 31 | diversity@1.0 | 51.0% |
| 32 | ows_dev@1.0 | 43.2% |
| 33 | port_trader@1.0 | 38.0% |
| 34 | wood_brick_expand@1.0 | 34.1% |
| 35 | longest_road@1.0 | 31.4% |
| 36 | dev_army@1.0 | 31.2% |
| 37 | city_rush@1.0 | 30.8% |

Full-strength archetypes head to head (row's score vs column):

| | no_trade_hoarder | robber_aggro | ows_dev | city_rush | wood_brick_expand | longest_road | dev_army | port_trader | diversity | baseline |
|---|---|---|---|---|---|---|---|---|---|---|
| no_trade_hoarder | — | 53% | 61% | 73% | 70% | 72% | 73% | 67% | 54% | 53% |
| robber_aggro | 47% | — | 59% | 71% | 68% | 70% | 72% | 65% | 52% | 50% |
| ows_dev | 39% | 41% | — | 59% | 62% | 65% | 58% | 54% | 42% | 41% |
| city_rush | 27% | 29% | 41% | — | 45% | 48% | 57% | 40% | 30% | 28% |
| wood_brick_expand | 30% | 32% | 38% | 55% | — | 53% | 51% | 46% | 34% | 32% |
| longest_road | 28% | 30% | 35% | 52% | 47% | — | 44% | 44% | 31% | 30% |
| dev_army | 27% | 28% | 42% | 43% | 49% | 56% | — | 40% | 30% | 30% |
| port_trader | 33% | 35% | 46% | 60% | 54% | 56% | 60% | — | 38% | 36% |
| diversity | 46% | 48% | 58% | 70% | 66% | 69% | 70% | 62% | — | 48% |
| baseline | 47% | 50% | 59% | 72% | 68% | 70% | 70% | 64% | 52% | — |

## 3. Evolution-strategy search

| Start | Generations | First confirmed | Best confirmed |
|---|---|---|---|
| no_trade_hoarder@0.25~j5 | 48 | 52.6% | 59.5% |
| dev_army@0.25 | 47 | 52.4% | 57.7% |
| diversity@0.25~j4 | 47 | 52.6% | 57.6% |

## 4. Champion (from `no_trade_hoarder@0.25~j5`, pool score 59.5%)

| Parameter | Baseline | Champion | Change |
|---|---|---|---|
| new_resource_bonus | 1.4 | 1.6 | +14% |
| generic_port | 1.5 | 1.4 | -7% |
| specific_port | 0.35 | 0.299 | -15% |
| settlement_priority | 1.3 | 1.16 | -10% |
| city_priority | 1.25 | 1.56 | +24% |
| road_priority | 0.9 | 1.11 | +23% |
| dev_priority | 0.7 | 1.05 | +50% |
| spot_value_scale | 30 | 22.5 | -25% |
| missing_penalty | 0.5 | 0.498 | -0% |
| road_decay | 0.5 | 0.777 | +55% |
| robber_self_penalty | 1.5 | 1.24 | -17% |
| hand_card_value | 0.3 | 0.423 | +41% |
| overflow_penalty | 0.6 | 0.617 | +3% |
| robber_steal_bonus | 0.5 | 0.58 | +16% |
| monopoly_min | 3 | 2.81 | -6% |
| extra_road_priority | 0 | 0.0296 | new |
| knight_eager | 0 | 0 | +0% |
| res_wood | 1 | 1.06 | +6% |
| res_brick | 1 | 1.15 | +15% |
| res_sheep | 0.8 | 0.9 | +13% |
| res_wheat | 1.1 | 1.13 | +3% |
| res_ore | 1.1 | 1.17 | +6% |
| accept_margin | 0.3 | 0.298 | -1% |
| max_proposals | 2 | 0 | -100% |
| allow_trades | 1 | 0 | -100% |

## 5. Ablations (score vs search pool)

| Ablation | Champion | Δ | Baseline | Δ |
|---|---|---|---|---|
| none (reference) | 59.3% | +0.0% | 50.3% | +0.0% |
| no_ports | 58.2% | -1.1% | 49.9% | -0.4% |
| no_diversity | 51.3% | -8.0% | 42.6% | -7.6% |
| no_player_trades | 59.3% | +0.0% | 52.9% | +2.6% |
| no_dev_cards | 50.8% | -8.5% | 45.0% | -5.2% |
| no_robber_logic | 57.1% | -2.2% | 48.0% | -2.3% |
| uniform_resources | 55.4% | -3.9% | 46.8% | -3.5% |
| no_hand_value | 58.2% | -1.1% | 49.4% | -0.9% |

Champion vs baseline, 200,000 fresh games: **60.13%** (±0.21%), avg 72.1 turns.

## 6. Champion in the Python engine vs every bot

| Bot | Opponent | Games | Score | 95% CI |
|---|---|---|---|---|
| champion | heuristic | 2000 | 62.7% | 60.6%–64.8% |
| champion | tracker | 2000 | 63.7% | 61.6%–65.8% |
| champion | random | 200 | 100.0% | 98.1%–100.0% |
| champion | mcts | 200 | 53.0% | 46.1%–59.8% |
| champion | rl | 2000 | 83.2% | 81.4%–84.7% |
| champion+tracking | heuristic | 2000 | 62.4% | 60.2%–64.4% |
| champion+tracking | tracker | 2000 | 63.1% | 61.0%–65.2% |
| champion+tracking | rl | 2000 | 83.0% | 81.2%–84.5% |
