# catan_1v1_bot

A 1v1 Settlers of Catan engine and bot in Python, with a browser UI to play against it.

- **Engine** with configurable rules. Defaults to [Colonist.io](https://colonist.io) 1v1 rules: 15 VP to win, balanced dice, friendly robber, discard over 9 cards.
- **Bots**: `random` (baseline), `heuristic` (pip/diversity/port valuation, trade logic), `mcts` (information-set MCTS with heuristic rollouts and a heuristic prior).
- **Trading**: bank and port trades, plus 1v1 player trades. The bot proposes offers and accepts or rejects yours by comparing its position value.
- **Web UI**: FastAPI backend with an SVG hex board; no frontend build step.
- **RL hook**: fixed action space (311 actions), observation encoder (906 floats), a Gym-style `CatanEnv`, and `PolicyBot` to plug in a learned policy.

## Status

Goal: a fast 1v1 bot that beats the public 1v1 bots, Qatan (the strongest open-source bot,
VINCO rank #1 by its own README) included. Measured so far (paired boards with seats swapped, 95% ranges):

| Result | Score |
|---|---|
| `sunXL2` raw net vs Qatan's raw net | Qatan wins 59–65% |
| Setup moves at 2,048 sims vs 256 (1,200 board pairs) | 52.3% (about 50.6–54.0) |
| Robber moves at 2,048 sims vs 256 (300 board pairs) | 53.7% (50.6–56.7) |
| Dominated-robber filter in the search bot (300 board pairs) | 48.8% (45.9–51.8), no gain |

In progress: training on Qatan-labelled games (`catan1v1.rl.qatanteach`, then `catan1v1.rl.teacher train`), then
self-play with Qatan as an opponent. Rough targets: even with Qatan in weeks, clearly ahead (55–60%) in months.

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

Measured strength (pure Python, about 1 ms per MCTS iteration, so 0.3 s think time is ~260 iterations and
1.0 s is ~870): at 400 iterations MCTS wins 62% of games against the heuristic (15/24, seats alternating);
at 100 iterations it's about even. It searches every decision, including setup, discards and trades.
Rollouts deeper than the default 2 turns score worse, not better.

## Live advice on Colonist.io

A Chrome extension shows our strongest network's suggested move while you play a 1v1 game on
[Colonist.io](https://colonist.io): the top moves, a win estimate and a mini map with the move highlighted.
It only reads the game data Colonist sends to your browser; it never makes moves for you.

The model is `models/net_a4.pt` (a 2.6M-parameter board-graph network: our self-play net `sunXL2`, then trained in four
rounds on QATAN's moves and win estimates). With 256-sim search it scores 51% against QATAN's raw network and 63%
against the previous model `net_a2` with the same search (200 pairs each). QATAN's full Fast bot is still well ahead:
its turn planning and playouts are stronger than our search.
The search spends more sims on moves the network is unsure of (`CATAN_ADVISOR_ADAPT=0` turns that off). It was trained
without player trades, so its accept/decline estimate for open trade offers is only a rough hint.

### Windows: one download, no install

1. Download `catan-colonist-advisor-windows.zip` from the
   [advisor-windows release](https://github.com/op-poyo/catan_1v1_bot/releases/tag/advisor-windows) and unzip it.
2. Load the extension once: open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and pick
   the unzipped `extension` folder.
3. Each game, double-click `catan-colonist-advisor.exe` (Windows may ask you to confirm with
   **More info → Run anyway**, since the file isn't signed), wait for "Ready", then open or reload the Colonist tab.
   Close the window to stop it.

The exe bundles Python, the model and our engine (`catan1v1/core`), and is built and tested on GitHub's Windows machines by
`.github/workflows/windows-advisor.yml`. The first start takes 10–20 s while it unpacks.

### Setup from source (once)

Needs Python 3.10+, a C++17 compiler (Linux or macOS; on Windows use WSL) and Chrome.

```bash
git clone https://github.com/op-poyo/catan_1v1_bot.git
cd catan_1v1_bot
pip install -e ".[colonist]" numpy                                # or: uv pip install -e ".[colonist]" numpy
```

Our engine (`catan1v1/core/core.cpp`) compiles itself on first use.

Benchmarks against external bots, and VINCO games, need those bots' own checkouts (see `catan1v1/external`).

Then load the extension: open `chrome://extensions`, turn on **Developer mode**, click **Load unpacked** and pick
the `extension/colonist` folder.

### Each game (from source)

1. Start the local helper and leave it running (it listens on `127.0.0.1:8765` only):

   ```bash
   python -m catan1v1.colonist.server            # --model path/to/other.pt to try another checkpoint
   ```

2. Open or reload the Colonist game tab. The advisor panel appears top right; drag it by its title, `–` hides it.

Room settings that match the training rules: 2 players, base map, **15 VP**, **discard limit 9**, balanced dice,
friendly robber. The panel warns when the room differs. Other settings still work, but the advice is less reliable.

The panel covers setup, rolling, building, bank and port trades, dev cards, the robber, discards and Road Building.
In 1v1 the opponent's resources are always known exactly, "Hide Bank Cards" included; only their unplayed dev cards are estimated, from the deck left and when they bought each card.

Panel features:
- **Top 4 moves**: click or hover a move to show it as a ghost on the mini-map and on the Colonist board (`on board` toggles the board ghost).
- **Strength**: `fast`, `normal` and `strong` run about 50, 200 and 800 search sims per move; setup and robber moves get 8× that (up to 2,000).
- **Plan**: the search's expected follow-up moves for the top suggestion, numbered on both boards.
- **Sure wins**: when a win this turn needs no luck (builds, trades, Year of Plenty, Road Building, Knights), the top move reads "Wins this turn: …" with the full sequence.
- **Opponent tracker**: their exact resources (from the bank counts, or replayed from the game log if Colonist withholds them), recent changes, the chance of each hidden dev card, cards played and the deck left.
- **Move review**: a win-chance graph, a warning when a move costs 5+ points, and your costliest moves at game end. A move's cost is the advisor's value of its best move minus yours, from the same search, so search noise between positions doesn't count.
- **Trade offers**: your win chance if an open player trade is accepted, against now.
All of these, plus the end of the game, have been checked in a full live game against a Colonist bot.

### Game analysis

The helper saves every Colonist game to the `games` folder (next to the exe, or the current folder from source).
To review them, double-click `analyse games.bat` in the Windows download, or open
`http://127.0.0.1:8765/analysis` while the helper runs (from source without the helper:
`python -m catan1v1.colonist.analyse [games folder]`, on port 8766). New games are analysed in the background, one at a time and paused while you play, about
3–5 minutes each, and cached in `games/.analysis`. After an update, games keep their old analysis; ones analysed before a change
worth redoing (a new net, or different win chances or move costs) are highlighted, with a button to rescan them.
Keep the whole `games` folder, `.analysis` included, when moving to a new download.
- **Games**: result, lowest win chance, a win-chance graph, dice luck, the points your moves cost, an opening
  grade (A–E, by win chance lost in setup) and flags (comebacks from under 10%, missed sure wins, costly moves),
  with filters.
- **Are the win chances right?**: how often you won from each win-chance band, over all finished games.
- **Each game**: a board replay with a slider (← → keys) and a clickable win-chance graph, the advisor's top moves
  and plan at each position, the biggest swings (dice, your move or theirs), costly moves, the opening and luck.
  Replay focus adds a turn log beside the board (each turn's roll, every move and the change in win chance).
  Where your move differs from the advisor's, the board shows both: the advisor's ringed in yellow, yours in red.
  The costliest 10 moves of each game are rechecked with a deeper search (1,600 sims per move), and settlement,
  city and robber choices come with the plain facts: dots of production, new resources, ports, dots blocked.
- **Progress**: trends over your finished games (points your moves cost, opening points lost, win rate, dice
  luck, each as a 10-game average) and where you lose points by move type, with your costliest examples.
- **Missed wins**: positions where a win this turn needed no luck but the game went on.

**TwoSheep.io** 1v1 games work too, with the same extension and helper: open a 1v1 game on
[twosheep.io](https://twosheep.io) and the panel appears. It reads the game the TwoSheep page has already decoded,
and gives the top moves, the win estimate and the planned line. The board ghost and the Colonist-specific trackers
(trade check, opponent tracker, move review) aren't wired up for TwoSheep yet. Only the base 1v1 board is supported.

To debug, set `CATAN_ADVISOR_TRACE=advice.jsonl` before starting the helper: it appends each update's phase,
errors and top moves (no game data) to that file.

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
  colonist/       live Colonist.io advisor: protocol decoding, state conversion, local helper
extension/colonist/  Chrome extension for the advisor panel
tests/
```

## License

MIT
