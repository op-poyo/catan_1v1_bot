"""Head-to-head benchmark of our bots against jvstokes/catan in jvstokes's engine.

Run with jvstokes's virtualenv (it needs MLX), e.g.
  PYTHONPATH=. ../jvstokes-catan/.venv/bin/python scripts/jv_match.py --ours champion \\
      --jv checkpoint:weights/catan.safetensors --games 200
Seats alternate; game i uses engine seed ``seed + i // 2`` so each board is played from both seats.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")


def _make_ours(name: str, think: float):
    from catan1v1.bots import make_bot

    if name == "mcts":
        return make_bot("mcts", time_limit=think)
    if name.startswith("search:"):
        from catan1v1.rl.search import SearchBot

        path, *cfg = name[7:].split(",")
        return SearchBot(path, *map(int, cfg))
    if name.startswith("net:"):
        from catan1v1.rl.netbot import NetBot

        return NetBot(name[4:])
    return make_bot(name)


def _play(args):
    i, ours_name, jv_spec, seed, think = args
    from catan1v1.external import jvstokes as J

    E = J.jv_engine()
    os.chdir(J.JV_DIR)
    from catan.players import load_player

    global _CACHE
    if "_CACHE" not in globals() or _CACHE[0] != (ours_name, jv_spec):
        _CACHE = ((ours_name, jv_spec), J.OurPlayer(_make_ours(ours_name, think), ours_name), load_player(jv_spec))
    _, ours, jv = _CACHE
    ours.fallbacks = ours.decisions = 0
    our_seat = i % 2
    game_seed = seed + i // 2
    g = E.Game(seed=game_seed)
    g.auto_forced()
    players = [None, None]
    players[our_seat], players[1 - our_seat] = ours, jv
    ours.reset(our_seat, game_seed)
    jv.reset(1 - our_seat, game_seed)
    t = [0.0, 0.0]
    while not g.over:
        p = g.decision
        t0 = time.time()
        a, _ = players[p].act(g)
        t[0 if p == our_seat else 1] += time.time() - t0
        g.apply(int(a))
        g.auto_forced()
    w = g.winner
    return {
        "game": i,
        "seed": game_seed,
        "our_seat": our_seat,
        "result": "win" if w == our_seat else ("loss" if w == 1 - our_seat else "draw"),
        "vp": [int(g.total_vp(our_seat)), int(g.total_vp(1 - our_seat))],
        "turns": int(g.state()["turn"]),
        "fallbacks": ours.fallbacks,
        "decisions": ours.decisions,
        "secs": [round(x, 2) for x in t],
    }


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="champion")
    ap.add_argument("--jv", default="checkpoint:weights/catan.safetensors")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--think", type=float, default=1.0, help="seconds per move for our mcts")
    ap.add_argument("--out", default=None, help="append per-game JSON lines here")
    a = ap.parse_args()
    if a.ours.startswith("net:"):
        a.ours = "net:" + os.path.abspath(a.ours[4:])
    if a.ours.startswith("search:"):
        path, *cfg = a.ours[7:].split(",")
        a.ours = ",".join(["search:" + os.path.abspath(path), *cfg])
    jobs = [(i, a.ours, a.jv, a.seed, a.think) for i in range(a.games)]
    rows, t0 = [], time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(_play, jobs):
            rows.append(r)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps({"ours": a.ours, "jv": a.jv, **r}) + "\n")
            if len(rows) % 10 == 0:
                w = sum(x["result"] == "win" for x in rows)
                print(f"{len(rows)}/{a.games}: {w} wins ({time.time() - t0:.0f}s)", flush=True)
    n = len(rows)
    w = sum(x["result"] == "win" for x in rows)
    d = sum(x["result"] == "draw" for x in rows)
    lo, hi = wilson(w, n)
    seat = [sum(x["result"] == "win" for x in rows if x["our_seat"] == s) for s in (0, 1)]
    fb = sum(x["fallbacks"] for x in rows)
    dec = sum(x["decisions"] for x in rows)
    spm_o = sum(x["secs"][0] for x in rows) / max(dec, 1)
    print(
        f"{a.ours} vs {a.jv}: {w}/{n} wins ({100 * w / n:.1f}%, 95% CI {100 * lo:.1f}-{100 * hi:.1f}), "
        f"draws {d}, wins by our seat {seat[0]}/{n - n // 2} first, {seat[1]}/{n // 2} second, "
        f"fallbacks {fb}/{dec}, our s/move {spm_o:.3f}, wall {time.time() - t0:.0f}s"
    )


if __name__ == "__main__":
    main()
