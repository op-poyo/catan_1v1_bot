"""Our net + search vs jvstokes's full player (weights/policy.txt), one game at a time in jvstokes's engine.

His code comes from his separate checkout (``JVSTOKES_DIR``). It loads its net through Apple-only MLX; here its
evaluator is swapped for his weights in our net class, so his full player runs on Linux/CUDA. Our side plays in our
own engine on a copy of each position.

python scripts/fullbot_match.py --games 40 --workers 4 --ours "sims=2048" --out runs/fullbot/a.jsonl
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

W: dict = {}


def _init(model: str, ours: str, theirs: str, belief: str = "", settle2: str = "plain"):
    import numpy as np
    import torch

    torch.set_num_threads(1)
    import sys
    import types

    mlx = types.ModuleType("mlx")
    mlx.core = types.SimpleNamespace(bfloat16=None)
    sys.modules.setdefault("mlx", mlx)
    sys.modules.setdefault("mlx.core", mlx.core)
    from catan1v1.core import engine as CE
    from catan1v1.core import search as CS
    from catan1v1.external.jvstokes import jv_engine
    from catan1v1.rl import hexzero as H
    from catan1v1.rl import jvsearch as J

    W["E"] = jv_engine()
    from catan import players as P
    from catan import search as JS

    jv = J.TorchEvaluator(H._JVNet())
    mine = J.TorchEvaluator(H.load(model))
    JS.load_evaluator = lambda *a, **k: jv
    W["theirs"] = P.load_player(theirs)
    sp = CS.SearchPlayer(mine, J.search_config(ours), max_searches=1)
    sp.use_belief = belief == "vp"

    class Ours(P.Player):
        """Our net and search, on a copy of the position in our engine."""

        name = f"ours({ours})"

        def act(self, game):
            g = CE.Game(config=CE.Config(auto_forced=0))
            g.set_flat(np.asarray(W["E"].encode_state(game.state()), np.int32))
            g.vp_belief = getattr(game, "vp_belief", None)
            if settle2 == "plain" and g.phase == 0 and int(g.state()["setup_step"]) >= 2:
                lg, _ = mine(g.obs(g.decision)[None].astype(np.float32), None, 1)
                return int(np.argmax(np.where(g.legal().astype(bool), lg[0], -np.inf))), None
            if belief == "dev":
                if sp._single is None:
                    sp._single = CS.SearchPool(1, sp.config)
                sp._single.set_dev_belief(0, getattr(game, "dev_belief", None))
            return int(sp.act(g)), None

    W["ours"] = Ours()
    W["belief"] = belief


def play(seed: int) -> dict:
    from catan1v1.bots.devtiming import DevTimer

    E = W["E"]
    t0 = time.time()
    our_seat = seed % 2
    players = [None, None]
    players[our_seat], players[1 - our_seat] = W["ours"], W["theirs"]
    for s, pl in enumerate(players):
        pl.reset(s, seed)
    game = E.Game(seed=seed)
    timer = DevTimer(our_seat) if W.get("belief") else None
    secs = [0.0, 0.0]
    while not game.over:
        legal = game.legal_actions()
        if len(legal) == 1:
            a = int(legal[0])
        else:
            d = game.decision
            if timer is not None and d == our_seat:
                if W["belief"] == "dev":
                    game.dev_belief = timer.hand_belief(game)
                else:
                    game.vp_belief = timer.belief(game)
            t = time.time()
            a, _ = players[d].act(game)
            secs[d] += time.time() - t
        if timer is not None:
            timer.observe(game, a)
        game.apply(int(a))
    w = int(game.winner)
    return {
        "seed": seed,
        "our_seat": our_seat,
        "winner": w,
        "win": 1.0 if w == our_seat else 0.5 if w not in (0, 1) else 0.0,
        "turn": int(game.info()[3]),
        "our_s": round(secs[our_seat]),
        "their_s": round(secs[1 - our_seat]),
        "secs": round(time.time() - t0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/hex2_u425.pt")
    ap.add_argument("--ours", default="sims=2048", help="our search config")
    ap.add_argument("--theirs", default="")
    ap.add_argument("--games", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--belief",
        nargs="?",
        const="vp",
        default="",
        choices=["", "vp", "dev"],
        help="our search samples the opponent's hidden VP cards (vp) or whole dev hand (dev) from timing",
    )
    ap.add_argument(
        "--settle2",
        default="plain",
        choices=["plain", "search"],
        help="our second settlement: the net's top move (plain) or the search's",
    )
    a = ap.parse_args()
    from catan1v1.external.jvstokes import JV_DIR

    theirs = a.theirs or open(os.path.join(JV_DIR, "weights/policy.txt")).read().strip()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(x)["seed"] for x in open(a.out)}
    seeds = [s for s in range(a.seed, a.seed + a.games) if s not in done]
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, _init, (a.model, a.ours, theirs, a.belief, a.settle2)) as pool, open(a.out, "a") as f:
        for r in pool.imap_unordered(play, seeds):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r, flush=True)


if __name__ == "__main__":
    main()
