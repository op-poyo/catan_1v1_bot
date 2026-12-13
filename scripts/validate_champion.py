"""Check the overnight champion in the Python engine against every other bot.

Usage: python scripts/validate_champion.py [--games 2000] [--mcts-games 200] [--model models/dagger3.pt]
"""

from __future__ import annotations

import argparse
import json
import os
import time

from catan1v1 import strategies as S
from catan1v1.bots import HeuristicBot, MCTSBot, RandomBot, TrackerBot
from catan1v1.simulate import match, win_rate_interval

OUT = "results/overnight"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--mcts-games", type=int, default=200)
    ap.add_argument("--think", type=float, default=0.2)
    ap.add_argument("--model", default="models/dagger3.pt")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    champ = json.load(open(os.path.join(OUT, "champion.json")))["params"]
    w = S.to_weights(champ)
    champion = S.to_bot(champ)
    tracked = TrackerBot(
        allow_trades=champion.allow_trades,
        max_proposals=champion.max_proposals,
        accept_margin=champion.accept_margin,
        weights=w,
    )
    opponents = [
        ("heuristic", HeuristicBot(), a.games),
        ("tracker", TrackerBot(), a.games),
        ("random", RandomBot(seed=1), 200),
        ("mcts", MCTSBot(time_limit=a.think, seed=1), a.mcts_games),
    ]
    if os.path.exists(a.model):
        from catan1v1.rl.model import RLBot

        opponents.append(("rl", RLBot(path=a.model), a.games))
    rows = []
    for who, bot in (("champion", champion), ("champion+tracking", tracked)):
        for name, opp, games in opponents:
            if who != "champion" and name in ("random", "mcts"):
                continue
            t0 = time.time()
            wa, wb, d, res = match(bot, opp, games, seed=777_000, workers=a.workers)
            lo, hi = win_rate_interval(wa + d / 2, games)
            row = {"bot": who, "opponent": name, "games": games, "wins": wa, "losses": wb, "draws": d,
                   "rate": (wa + d / 2) / games, "ci": [lo, hi],
                   "avg_turns": sum(r.turns for r in res) / games}  # fmt: skip
            rows.append(row)
            print(f"{who:18s} vs {name:10s} {row['rate']:.1%} (95% CI {lo:.1%}-{hi:.1%}) over {games} "
                  f"({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
    json.dump(rows, open(os.path.join(OUT, "python_validation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
