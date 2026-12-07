# catan-1v1-bot

A 1v1 Settlers of Catan engine and bot in Python, with a browser UI to play against it.

- **Engine** with configurable rules. Defaults to [Colonist.io](https://colonist.io) 1v1 rules: 15 VP to win, balanced dice, friendly robber, discard over 9 cards.
- **Bots**: `random` (baseline), `heuristic` (pip/diversity/port valuation, trade logic), `mcts` (information-set MCTS with heuristic rollouts and a heuristic prior).
- **Trading**: bank and port trades, plus 1v1 player trades. The bot proposes offers and accepts or rejects yours by comparing its position value.
- **Web UI**: FastAPI backend with an SVG hex board; no frontend build step.
- **RL hook**: fixed action space (311 actions), observation encoder (906 floats), a Gym-style `CatanEnv`, and `PolicyBot` to plug in a learned policy.

## Install

```bash
pip install -e ".[dev]"   # or: uv pip install -e ".[dev]"
```

Python 3.10+.

## Play in the browser

```bash
catan1v1 serve            # http://127.0.0.1:8000
```

Choose the opponent bot, MCTS think time, your seat, rules preset and seed, then start a game.
Click vertices to build settlements/cities, edges for roads and hexes to move the robber.
Bank trades and trade offers to the bot are made from the trade panel.

## Bot vs bot

```bash
catan1v1 bench heuristic random --games 50
catan1v1 bench mcts heuristic --games 10 --think 0.5 -v
catan1v1 bench heuristic heuristic --rules standard
```

Seats alternate between games so neither bot always moves first.

## Rules

Rules live in `catan1v1/rules.py` as a frozen `Rules` dataclass with two presets:

| Setting | `colonist_1v1` (default) | `standard` |
|---|---|---|
| VP to win | 15 | 10 |
| Discard when holding more than | 9 | 7 |
| Balanced dice | yes | no |
| Friendly robber (can't target players with ≤ 2 VP) | yes | no |
| Player trades | yes | yes |

Override any field:

```python
from catan1v1 import GameState, get_rules

rules = get_rules("colonist_1v1", vp_to_win=12, friendly_robber=False)
state = GameState(rules, seed=42)
```

## Using the engine

```python
from catan1v1 import GameState
from catan1v1.bots import HeuristicBot, MCTSBot

state = GameState(seed=1)
bots = [MCTSBot(time_limit=0.5), HeuristicBot()]
while not state.is_over:
    state.apply(bots[state.decider()].decide(state))
print("winner", state.winner)
```

`state.decider()` is the player who must act now (it differs from `state.current` during discards and trade responses).

## RL extension point

```python
from catan1v1.bots import HeuristicBot, PolicyBot
from catan1v1.rl import CatanEnv, encode, legal_mask

env = CatanEnv(opponent=HeuristicBot(), seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(info["legal_mask"].index(1))

bot = PolicyBot(lambda obs, mask: my_network(obs, mask))  # falls back to heuristic on illegal output
```

`MCTSBot.prior()` can also be overridden to use a learned policy as the search prior, AlphaZero-style.

## Development

```bash
pytest -q
ruff check . && ruff format --check .
```

## Layout

```
catan1v1/
  board.py        hex/vertex/edge topology, board generation
  rules.py        Rules dataclass and presets
  game.py         GameState, actions, legal move generation
  bots/           random, heuristic, MCTS, policy adapter
  rl/             action space, observation encoding, env
  server/         FastAPI app and static web UI
  simulate.py     bot-vs-bot matches
  cli.py          `catan1v1 serve|bench`
tests/
```

## License

MIT
