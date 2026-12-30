# 4-player framework

Colonist's 4-player base game (10 VP, discard above 7, random dice, player trades), built next to the 1v1
stack without changing it. Everything lives in `catan1v1/four/` and `catan1v1/colonist/four.py`.

## Engine (`four/engine.py`)
- 2-4 players, integer actions (300), snake setup, robber with a choice of victim, Longest Road and Largest Army
  across all seats.
- Player trades as Colonist runs them: the player to move offers `n` of one resource (1 or 2) for 1 of another;
  each other player accepts or declines in turn; the offerer confirms one who accepted, or cancels. 2 offers a turn.
- `determinize(seat, rng, hands)` redraws what a seat can't see: other players' dev cards, and their resource
  hands when a belief sampler supplies them.
- Python reference (about 45,000 moves/s with random play), and a C++ port for self-play (`four/core4.cpp`,
  `four/fast.py`). The C++ engine is checked against the Python one: same legal moves, same features for every
  seat, same position after every move that doesn't depend on luck (420,000+ moves, 2-4 players, both dice).

## Net and search
- `four/features.py`: the position from one seat, seats rotated so that seat comes first; other hands as counts.
- `four/net.py`: residual MLP, policy over all actions and a win distribution over the 4 seats.
- `four/search.py`: max-n PUCT. Each node keeps every seat's average share of the win and each player picks the
  move best for themselves. Every simulation samples the hidden information again.
- The same search in C++ (`fast.Pool`) runs hundreds of searches at once and sends all their leaves to the net
  in one GPU batch: about 65,000 net evaluations a second on a T4 with 8 CPU threads (about 300 searched moves a
  second at 200 simulations).

## Training (`four/train.py`)
Expert iteration, like the 1v1 loop. The first net learns from the heuristic bots' games (`--bootstrap`). Each
round: self-play with search on the C++ engine (a share of seats can be outside opponents), fit the policy to
visit counts and the value to the result, then arenas against the previous best net and the heuristic bots that
play each board from every seat (25% is even). After `--warmup` rounds, a new net is kept only if it beats the old
one. `--python` runs the reference engine instead (slow; for checks).

    python -m catan1v1.four.train loop --dir runs/four --rounds 20 --games 2000 --sims 200 --envs 512
    python -m catan1v1.four.train arena --net runs/four/best.pt --opp heuristic --eval-boards 200

Outside opponents (TurtleLions' `catan-rl`, TSVRN9's `settlers_of_catan_rl`, Catanatron AlphaBeta, JSettlers)
plug in through `opponent()` once an adapter maps their moves to ours. They run as opponents only.

## Colonist side (`colonist/four.py`)
- Position: the board is fitted by geometry. Other players' hands are a belief: exact sizes, the cards the log
  shows, and the rest dealt so the bank adds up. The search samples a new draw each simulation.
- Advice: top moves with your win chance, every seat's win chance, trades worth offering (who would take each:
  those it also helps) and replies to offers made to you (win chance if you accept vs decline).
- Review: each of your moves against the search's best, in points of your own win chance, plus every seat's
  win chance over the game.
- The helper switches to this path by itself when a game has more than 2 players.

## Not done yet
- No 4-player Colonist game has been captured, so the field names for open trade offers (`tradeState`) and for
  steals between two other players are unconfirmed. Capture one game and check `incoming_offers` and `belief`.
- No trained net: until one exists the advice uses a VP-share stand-in and says so.
- The analysis page, Practice and the move explanations are 1v1 only.
