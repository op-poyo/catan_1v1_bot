"""Outside 4-player bots as teachers and arena opponents, run in their own venv as worker processes.

    python -m catan1v1.four.teacher gen --out runs/four/teach --games 2000 --workers 8
    python -m catan1v1.four.teacher check --games 4

``V89W_DIR`` points at a checkout of TSVRN9/settlers_of_catan_rl with its venv and engine built and
``checkpoints_value/v89w.pt`` rebuilt from ``web/public/models/v89w.bin``. Moves our engine can't express (offers
other than 1-2 of one resource for 1 of another, a third offer in a turn) fall back to the same search without offers.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from multiprocessing import Pool

import numpy as np

from . import engine as E
from . import features as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
V89W_DIR = os.environ.get("V89W_DIR", os.path.join(os.path.dirname(ROOT), "ext_settlers_of_catan_rl"))
MAP_RES = {"BUILD_SETTLEMENT": "settle", "BUILD_CITY": "city", "BUILD_ROAD": "road"}


def export(g: E.Game) -> dict:
    """Our full state in the worker's terms (our ids; the worker maps them)."""
    return {
        "n": g.n,
        "hand": g.hand,
        "dev": g.dev,
        "dev_new": g.dev_new,
        "played": g.played,
        "left": g.left,
        "bank": g.bank,
        "deck": g.deck,
        "node_owner": g.node_owner,
        "node_level": g.node_level,
        "edge_owner": g.edge_owner,
        "robber": g.robber,
        "cur": g.cur,
        "decision": g.decision,
        "phase": g.phase,
        "turn": g.turn,
        "rolled": g.rolled,
        "dev_played": g.dev_played,
        "free_roads": g.free_roads,
        "discard_left": g.discard_left,
        "road_len": g.road_len,
        "lr": g.lr,
        "la": g.la,
        "offer": list(g.offer) if g.offer else None,
        "answers": {str(k): v for k, v in g.answers.items()},
        "knight": g.ret == E.PRE_ROLL or (g.phase in (E.ROBBER, E.STEAL) and g.dev_played and g.last_roll != 7),
        "public_vp": [g.public_vp(p) for p in range(g.n)],
        "total_vp": [g.total_vp(p) for p in range(g.n)],
    }


class V89W:
    """One worker process; ``act(g)`` is our action id. Keeps the victim of its robber move for the steal."""

    def __init__(self, trade: bool = True):
        env = dict(os.environ, OUR_REPO=ROOT, OMP_NUM_THREADS="1")
        self.p = subprocess.Popen(
            [os.path.join(V89W_DIR, ".venv/bin/python"), os.path.join(ROOT, "catan1v1/four/ext/v89w_worker.py")],
            cwd=V89W_DIR,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.board = None
        self.trade = trade
        self.victim: dict = {}  # board -> victim of its last robber move there (one bot may play many games)
        self.fallbacks = 0

    def _ask(self, m: dict) -> dict:
        self.p.stdin.write(json.dumps(m) + "\n")
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("v89w worker died")
        return json.loads(line)

    def close(self) -> None:
        self.p.kill()

    def act(self, g: E.Game) -> int:
        legal = g.legal_actions()
        if len(legal) == 1:
            return legal[0]
        b = g.board
        key = (tuple(b.hex_resource), tuple(b.hex_number), tuple(map(tuple, b.port_edges)))
        if self.board != key:
            bd = {"hex_resource": list(b.hex_resource), "hex_number": list(b.hex_number),
                  "port_edges": [list(x) for x in b.port_edges]}  # fmt: skip
            self._ask({"board": bd})
            self.board = key
        if g.phase == E.STEAL:
            v = self.victim.pop(key, None)
            if v not in g.victims():
                v = max(g.victims(), key=lambda q: sum(g.hand[q]))
            a = E.BASE["steal"] + v
            return a if a in legal else legal[0]
        for k in (3 if self.trade else 0, 0):
            mv = self._ask({"state": export(g), "trade_search": k})["move"]
            a = self.to_action(g, mv)
            if a is not None and a in legal:
                return a
        self.fallbacks += 1
        end = E.BASE["end"]
        return end if end in legal else legal[0]

    def values(self, g: E.Game) -> np.ndarray:
        """Its win probability for each seat (normalised to sum to 1), for the position ``act`` last saw."""
        v = np.asarray(self._ask({"values": export(g)})["values"], np.float64)
        return (v / v.sum()) if v.sum() > 0 else np.full(g.n, 1 / g.n)

    def to_action(self, g: E.Game, mv) -> int | None:
        if mv is None:
            return None
        t, x, y, z = mv
        B = E.BASE
        if t in MAP_RES:
            return B[MAP_RES[t]] + x
        if t == "MOVE_ROBBER":
            if y >= 0:
                self.victim[self.board] = y
            return B["robber"] + x
        if t == "ROLL":
            return B["roll"]
        if t == "END_TURN":
            return B["end"]
        if t == "BUY_DEVELOPMENT_CARD":
            return B["buy_dev"]
        if t == "PLAY_KNIGHT_CARD":
            return B["knight"]
        if t == "PLAY_ROAD_BUILDING":
            return B["road_building"]
        if t == "PLAY_MONOPOLY":
            return B["mono"] + x
        if t == "PLAY_YEAR_OF_PLENTY":
            return B["yop"] + E.YOP_PAIRS.index((min(x, y), max(x, y)))
        if t == "DISCARD_RESOURCE":
            return B["discard"] + x
        if t == "MARITIME_TRADE":
            return B["bank"] + E.BANKS.index((x, z))
        if t == "OFFER_TRADE":
            give, get = x, y
            gs, ts = [r for r in range(5) if give[r]], [r for r in range(5) if get[r]]
            if len(gs) == 1 and len(ts) == 1 and give[gs[0]] in (1, 2) and get[ts[0]] == 1:
                return B["offer"] + E.OFFERS.index((give[gs[0]], gs[0], ts[0]))
            return None
        if t == "ACCEPT_TRADE":
            return B["accept"]
        if t == "REJECT_TRADE":
            return B["decline"]
        if t == "CONFIRM_TRADE":
            return B["confirm"] + x
        if t == "CANCEL_TRADE":
            return B["cancel"]
        return None


def teacher_game(seed: int) -> dict:
    """Four v89w seats in our engine; every decision with a choice becomes a one-hot policy row."""
    bots = [V89W() for _ in range(4)]
    try:
        g = E.Game(seed=seed)
        rows = []
        k = 0
        while not g.over and k < 5000:
            k += 1
            d = g.decision
            legal = g.legal_actions()
            a = bots[d].act(g)
            if len(legal) > 1:
                pi = np.zeros(E.NUM_ACTIONS, np.float32)
                pi[a] = 1
                rows.append((F.observe(g, d), F.mask(g), pi, d, bots[d].values(g)))
            g.apply(a)
        res = g.result()
        fb = sum(b.fallbacks for b in bots)
    finally:
        for b in bots:
            b.close()
    z = np.array([[res[(r[3] + j) % g.n] for j in range(F.N)] for r in rows], np.float32).reshape(-1, F.N)
    tv = np.array([[r[4][(r[3] + j) % g.n] for j in range(F.N)] for r in rows], np.float32).reshape(-1, F.N)
    return {
        "obs": np.stack([r[0] for r in rows]),
        "mask": np.stack([r[1] for r in rows]),
        "pi": np.stack([r[2] for r in rows]),
        "z": z,
        "tv": tv,
        "winner": g.winner,
        "turns": g.turn,
        "fallbacks": fb,
        "moves": k,
    }


def gen(out: str, games: int, workers: int, seed: int, shard: int = 100) -> None:
    os.makedirs(out, exist_ok=True)
    done = {f for f in os.listdir(out) if f.endswith(".npz")}
    for s0 in range(seed, seed + games, shard):
        name = f"t{s0}.npz"
        if name in done:
            continue
        t = time.time()
        with Pool(workers) as p:
            parts = p.map(teacher_game, range(s0, min(s0 + shard, seed + games)), chunksize=1)
        np.savez_compressed(
            os.path.join(out, name),
            **{k: np.concatenate([x[k] for x in parts]) for k in ("obs", "mask", "pi", "z", "tv")},
        )
        fin = sum(x["winner"] >= 0 for x in parts)
        print(
            f"{name}: {len(parts)} games, {fin} finished, {sum(len(x['pi']) for x in parts)} rows, "
            f"{np.mean([x['turns'] for x in parts]):.0f} turns, {sum(x['fallbacks'] for x in parts)} fallbacks, "
            f"{time.time() - t:.0f}s",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "check"])
    ap.add_argument("--out", default="runs/four/teach")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=100)
    a = ap.parse_args()
    if a.cmd == "check":
        for s in range(a.seed, a.seed + a.games):
            t = time.time()
            r = teacher_game(s)
            print(
                f"seed {s}: winner {r['winner']} turns {r['turns']} rows {len(r['pi'])} moves {r['moves']} "
                f"fallbacks {r['fallbacks']} {time.time() - t:.0f}s",
                flush=True,
            )
    else:
        gen(a.out, a.games, a.workers, a.seed, a.shard)


if __name__ == "__main__":
    main()
