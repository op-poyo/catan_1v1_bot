"""Our net (or jvstokes's) against Catanatron's bots, inside Catanatron's engine, under standard or Colonist 1v1 rules.

Colonist rules: first to 15, discard above 9, friendly robber (no robbing a player under 3 public points) and
Colonist's balanced dice (jvstokes's port of them). Standard: first to 10, discard above 7, normal dice.
Each of our decisions rebuilds the position as a jvstokes engine state (the opponent's hidden dev cards are filled
with the likeliest kinds, as in the Colonist advisor) and maps the chosen move back to Catanatron's action.
Catanatron's bots read the full game state, hidden cards included.

  python -m catan1v1.rl.catanatron_match --model models/plus_u4200.pt --ours search:sims=256 --opp ab --rules colonist
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from multiprocessing import get_context

import numpy as np

RULES = {
    "colonist": dict(vps_to_win=15, discard_limit=9, friendly_robber=True, balanced=True),
    "standard": dict(vps_to_win=10, discard_limit=7, friendly_robber=False, balanced=False),
}
CRES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
C2J = {"WOOD": 1, "BRICK": 0, "SHEEP": 2, "WHEAT": 3, "ORE": 4}
NODE_XY = {"NORTH": (0, -1), "NORTHEAST": (0.866, -0.5), "SOUTHEAST": (0.866, 0.5),
           "SOUTH": (0, 1), "SOUTHWEST": (-0.866, 0.5), "NORTHWEST": (-0.866, -0.5)}  # fmt: skip
HEX_ORDER = ("NORTH", "NORTHEAST", "SOUTHEAST", "SOUTH", "SOUTHWEST", "NORTHWEST")
_PATCHED = False


def patch_catanatron() -> None:
    """Balanced dice (when a game carries ``state._bdice``) and Colonist's friendly robber: no robber next to any
    player, the mover included, under 3 public points (as jvstokes's engine)."""
    global _PATCHED
    if _PATCHED:
        return
    import catanatron.apply_action as AA
    import catanatron.models.actions as MA
    from catanatron.models.enums import ActionRecord
    from catanatron.state_functions import player_key

    orig = AA.apply_roll

    def apply_roll(state, action, action_record=None):
        bd = getattr(state, "_bdice", None)
        if bd is not None and action_record is None:
            seat = state.color_to_index[action.color]
            total = int(state.random.choices(range(2, 13), weights=bd.distribution(seat))[0])
            d1 = state.random.choice([a for a in range(1, 7) if 1 <= total - a <= 6])
            bd.update(seat, total)
            action_record = ActionRecord(action=action, result=(d1, total - d1))
        return orig(state, action, action_record)

    def blocks_low_vp(state, color, action):
        tile = state.board.map.land_tiles[action.value[0]]
        for node_id in tile.nodes.values():
            b = state.board.buildings.get(node_id)
            if b is not None and state.player_state[f"{player_key(state, b[0])}_VICTORY_POINTS"] < 3:
                return True
        return False

    AA.apply_roll = apply_roll
    MA._robber_action_blocks_low_vp_enemy = blocks_low_vp
    _PATCHED = True


class Board:
    """Catanatron map <-> jvstokes engine ids (fitted by jvstokes's board mapper, as for Colonist and VINCO)."""

    def __init__(self, m):
        from catanatron.models.map import PORT_DIRECTION_TO_NODEREFS, Port

        from ..colonist.state import D

        self.coords = list(m.land_tiles)
        tiles = [m.land_tiles[c] for c in self.coords]
        self.tile_ix = {c: i for i, c in enumerate(self.coords)}
        edges = sorted({tuple(sorted(e)) for t in tiles for e in t.edges.values()})
        self.edge_ix = {e: j for j, e in enumerate(edges)}

        def center(c):
            q, r = c[0], c[2]
            return 1.7320508 * (q + r / 2), 1.5 * r

        node_xy = {}
        for c, t in zip(self.coords, tiles):
            cx, cy = center(c)
            for ref, n in t.nodes.items():
                dx, dy = NODE_XY[ref.value]
                node_xy.setdefault(n, (cx + dx, cy + dy))
        ports = []
        for p in m.ports_by_id.values():
            if isinstance(p, Port):
                a, b = PORT_DIRECTION_TO_NODEREFS[p.direction]
                r = p.resource
                ports.append({"nodes": [p.nodes[a], p.nodes[b]], "resource": None if r is None else C2J[r],
                              "ratio": 3 if r is None else 2})  # fmt: skip
        self.b = {
            "hex_nodes": [[t.nodes[next(k for k in t.nodes if k.value == d)] for d in HEX_ORDER] for t in tiles],
            "edge_nodes": [list(e) for e in edges],
            "hex_positions": [center(c) for c in self.coords],
            "node_positions": [node_xy[n] for n in range(54)],
            "resources": [None if t.resource is None else C2J[t.resource] for t in tiles],
            "numbers": [t.number for t in tiles],
            "ports": ports,
        }
        self.bm = D.map_board(self.b)
        self.tile_res, self.tile_num = self.bm.tiles(self.b)
        self.node_port = self.bm.node_ports(self.b)

    def to_jv(self, a) -> int | None:
        from catanatron.models.enums import ActionType as T

        from ..external.jvstokes import E

        t, v = a.action_type, a.value
        if t == T.BUILD_SETTLEMENT:
            return E.A_SETTLE + int(self.bm.node[v])
        if t == T.BUILD_CITY:
            return E.A_CITY + int(self.bm.node[v])
        if t == T.BUILD_ROAD:
            return E.A_ROAD + int(self.bm.edge[self.edge_ix[tuple(sorted(v))]])
        if t == T.MOVE_ROBBER:
            return E.A_ROBBER + int(self.bm.tile[self.tile_ix[v[0]]])
        if t == T.MARITIME_TRADE:
            return E.A_TRADE + E.TRADE_PAIRS.index((C2J[v[0]], C2J[v[4]]))
        if t == T.PLAY_YEAR_OF_PLENTY:
            pair = tuple(sorted(C2J[r] for r in (v if len(v) == 2 else (v[0], v[0]))))
            return E.A_YOP + E.YOP_PAIRS.index(pair)
        if t == T.PLAY_MONOPOLY:
            return E.A_MONO + C2J[v]
        if t == T.DISCARD_RESOURCE:
            return E.A_DISCARD + C2J[v]
        return {T.BUY_DEVELOPMENT_CARD: E.A_BUYDEV, T.PLAY_KNIGHT_CARD: E.A_KNIGHT, T.PLAY_ROAD_BUILDING: E.A_ROADB,
                T.ROLL: E.A_ROLL, T.END_TURN: E.A_END}.get(t)  # fmt: skip

    def state(self, s, me: int) -> dict:
        """jvstokes state dict for Catanatron state ``s``, seen by seat ``me``."""
        from catanatron.models.enums import ActionType as T

        from ..colonist.state import D

        P = s.player_state
        b = dict(self.b)
        own, lev = [None] * 54, [0] * 54
        for n, (col, kind) in s.board.buildings.items():
            own[n], lev[n] = s.color_to_index[col], 1 if kind == "SETTLEMENT" else 2
        roads = [None] * 72
        for e, col in s.board.roads.items():
            roads[self.edge_ix[tuple(sorted(e))]] = s.color_to_index[col]
        b.update(buildings=own, levels=lev, roads=roads)
        st = D._template()
        st["tile_res"], st["tile_num"], st["node_port"] = self.tile_res, self.tile_num, self.node_port
        owner, level, road = self.bm.pieces(b, lambda q: q)
        st["node_owner"], st["node_level"], st["edge_owner"] = owner, level, road
        st["robber"] = int(self.bm.tile[self.tile_ix[s.board.robber_coordinate]])
        DEVK = {"KNIGHT": D.KNIGHT, "VICTORY_POINT": D.VPCARD, "ROAD_BUILDING": D.ROADB,
                "YEAR_OF_PLENTY": D.YOP, "MONOPOLY": D.MONO}  # fmt: skip
        dev = np.zeros((2, 5), np.int64)
        dev_new = np.zeros((2, 5), np.int64)
        played = np.zeros((2, 5), np.int64)
        for q in (0, 1):
            for c, k in DEVK.items():
                played[q, k] = P.get(f"P{q}_PLAYED_{c}", 0)
        for c, k in DEVK.items():
            n = P[f"P{me}_{c}_IN_HAND"]
            old = c == "VICTORY_POINT" or P.get(f"P{me}_{c}_OWNED_AT_START", False)
            (dev if old else dev_new)[me, k] = n
        op = 1 - me
        pool = D.DEV_DECK - dev[me] - dev_new[me] - played[0] - played[1]
        for _ in range(sum(P[f"P{op}_{c}_IN_HAND"] for c in DEVK)):  # their hidden cards: likeliest kinds
            c = int(np.argmax(pool))
            pool[c] -= 1
            dev[op, c] += 1
        pool = np.maximum(pool, 0)
        deck = [c for c in range(5) for _ in range(int(pool[c]))]
        st["deck_n"] = len(deck)
        st["deck"] = np.array(deck + [0] * (25 - len(deck)), np.int32)
        for q in (0, 1):
            o = owner == q
            ns, nc = int((o & (level == 1)).sum()), int((o & (level == 2)).sum())
            st[f"p{q}_res"] = np.array([P[f"P{q}_{r}_IN_HAND"] for r in ("BRICK", "WOOD", "SHEEP", "WHEAT", "ORE")],
                                       np.int32)  # fmt: skip
            st[f"p{q}_dev"], st[f"p{q}_dev_new"] = dev[q].astype(np.int32), dev_new[q].astype(np.int32)
            st[f"p{q}_played"] = played[q].astype(np.int32)
            st[f"p{q}_settlements_left"], st[f"p{q}_cities_left"] = 5 - ns, 4 - nc
            st[f"p{q}_roads_left"] = 15 - int((road == q).sum())
            st[f"p{q}_ratio"] = D._ratios(self.node_port, owner, q)
            st[f"p{q}_n_settle"], st[f"p{q}_n_city"] = ns, nc
        bank = s.resource_freqdeck
        st["bank"] = np.array([bank[1], bank[0], bank[2], bank[3], bank[4]], np.int32)
        turn, cur, dec = s.current_turn_index, s.current_turn_index, s.current_player_index
        rolled = bool(P[f"P{cur}_HAS_ROLLED"])
        prompt = s.current_prompt.value
        if s.is_initial_build_phase:
            phase = D.P_SETUP_SETTLE if prompt == "BUILD_INITIAL_SETTLEMENT" else D.P_SETUP_ROAD
        elif s.is_discarding:
            phase = D.P_DISCARD
        elif prompt == "MOVE_ROBBER":
            phase = D.P_ROBBER
        elif s.is_road_building:
            phase = D.P_FREE_ROAD
        else:
            phase = D.P_MAIN if rolled else D.P_PRE_ROLL
        st["phase"], st["cur"], st["decision"] = phase, turn, dec
        st["setup_step"] = min(int((road >= 0).sum()), 4) if s.is_initial_build_phase else 4
        st["last_settle"] = -1
        if phase == D.P_SETUP_ROAD:
            st["last_settle"] = int(self.bm.node[s.buildings_by_color[s.colors[cur]]["SETTLEMENT"][-1]])
        st["dev_played"] = int(bool(P[f"P{cur}_HAS_PLAYED_DEVELOPMENT_CARD_IN_TURN"]))
        st["free_roads"] = int(s.free_roads_available) if s.is_road_building else 0
        st["ret_phase"] = D.P_MAIN if rolled else D.P_PRE_ROLL
        st["discard_left"] = np.array(s.discard_counts if s.is_discarding else [0, 0], np.int32)
        st["lr_holder"] = next((q for q in (0, 1) if P[f"P{q}_HAS_ROAD"]), -1)
        st["la_holder"] = next((q for q in (0, 1) if P[f"P{q}_HAS_ARMY"]), -1)
        st["winner"], st["truncated"], st["nactions"] = -1, 0, 0
        recs = s.action_records
        rolls = [r for r in recs if r.action.action_type == T.ROLL]
        st["last_roll"] = sum(rolls[-1].result) if rolls and rolled else 0
        st["turn"] = sum(1 for r in recs if r.action.action_type == T.END_TURN)
        bd = getattr(s, "_bdice", None)
        st["balanced"] = int(bd is not None)
        if bd is not None:
            st.update(bd.fields())
        g = D._scratch_game()
        g.set_state(st)
        for q in (0, 1):
            st[f"p{q}_road_len"] = g.longest_road(q)
        return st


def our_player_class():
    from catanatron.models.player import Player

    class NetPlayer(Player):
        """Our net (greedy) or our net with jvstokes's search, playing in Catanatron."""

        LABEL = "catan1v1"

        def __init__(self, color, net, sims: int, cfg, stats: dict):
            super().__init__(color)
            self.net, self.sims, self.cfg, self.stats = net, sims, cfg, stats
            self.dev = next(net.parameters()).device
            self.board, self.pool, self.ev = None, None, None

        def decide(self, game, playable_actions):
            import torch

            from ..external.jvstokes import E
            from .jvsearch import TorchEvaluator, search_config

            if len(playable_actions) == 1:
                return playable_actions[0]
            t0 = time.time()
            s = game.state
            if self.board is None:
                self.board = Board(s.board.map)
            me = s.color_to_index[self.color]
            g = E.Game(seed=0, config=self.cfg)
            g.set_state(self.board.state(s, me))
            amap: dict = {}
            for a in playable_actions:
                j = self.board.to_jv(a)
                if j is not None and (j not in amap or (a.action_type.value == "MOVE_ROBBER" and a.value[1])):
                    amap[j] = a
            legal = g.legal().astype(bool)
            keys = [j for j in amap if legal[j]]
            self.stats["decisions"] += 1
            if len(keys) != len(playable_actions):
                self.stats["mismatch"] += 1
            if not keys:
                self.stats["fallback"] += 1
                return playable_actions[0]
            if self.sims:
                if self.pool is None:
                    from catan import search as S

                    self.ev = TorchEvaluator(self.net, fast=False)
                    self.pool = S.SearchPool(1, search_config(f"sims={self.sims}", threads=1))
                self.pool.set_root(0, g, me)
                self.pool.run(self.ev)
                r = self.pool.result(0)
                a = int(r["action"])
                if a not in keys:
                    a = max(keys, key=lambda j: r["policy"][j])
            else:
                obs = g.obs(me, version=2)[None].astype(np.float32)
                with torch.no_grad():
                    lg = self.net(torch.from_numpy(obs).to(self.dev))[0][0].float().cpu().numpy()
                a = max(keys, key=lambda j: lg[j])
            self.stats["dsecs"] += time.time() - t0
            return amap[a]

    return NetPlayer


def opponent(kind: str, color):
    from catanatron.models.player import RandomPlayer
    from catanatron.players.minimax import AlphaBetaPlayer
    from catanatron.players.value import ValueFunctionPlayer
    from catanatron.players.weighted_random import WeightedRandomPlayer

    name, _, arg = kind.partition(":")
    if name == "ab":
        return AlphaBetaPlayer(color, AlphaBetaPlayer.Params(depth=int(arg or 2), prunning=True))
    return {"value": ValueFunctionPlayer, "weighted": WeightedRandomPlayer, "random": RandomPlayer}[name](color)


_W: dict = {}


def _init(model: str, ours: str, rules: str) -> None:
    import torch

    torch.set_num_threads(1)
    from ..colonist.state import D
    from . import hexzero as H

    patch_catanatron()
    _W["net"] = H._JVNet().eval() if model == "jv" else H.load(model).eval()
    kv = dict(x.split("=") for x in ours.partition(":")[2].split(",") if x)
    _W["sims"] = int(kv.get("sims", 0)) if ours.startswith("search") else 0
    r = RULES[rules]
    _W["cfg"] = D.engine_config({"victory_points": r["vps_to_win"], "discard_limit": r["discard_limit"],
                                 "friendly_robber": r["friendly_robber"]}, balanced=r["balanced"])  # fmt: skip
    _W["rules"] = r


def _game(args) -> dict:
    seed, opp = args
    from catanatron import Color, Game

    from ..colonist.state import D

    r = _W["rules"]
    stats = {"decisions": 0, "mismatch": 0, "fallback": 0, "dsecs": 0.0}
    ours = our_player_class()(Color.RED, _W["net"], _W["sims"], _W["cfg"], stats)
    game = Game([ours, opponent(opp, Color.BLUE)], seed=seed, discard_limit=r["discard_limit"],
                friendly_robber=r["friendly_robber"], vps_to_win=r["vps_to_win"])  # fmt: skip
    if r["balanced"]:
        game.state._bdice = D.BalancedDice()
    t0 = time.time()
    w = game.play()
    first = game.state.colors[0] == Color.RED
    return {"seed": seed, "win": None if w is None else int(w == Color.RED), "first": first,
            "turns": game.state.num_turns, "secs": time.time() - t0, **stats}  # fmt: skip


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if not n:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/plus_u4200.pt", help="checkpoint, or 'jv' for jvstokes's net")
    ap.add_argument("--ours", default="plain", help="'plain' or 'search:sims=N'")
    ap.add_argument("--opp", default="ab", help="ab[:depth] (alpha-beta), value, weighted, random")
    ap.add_argument("--rules", default="colonist", choices=sorted(RULES))
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # many small CPU workers
    t0 = time.time()
    jobs = [(a.seed + i, a.opp) for i in range(a.games)]
    with get_context("spawn").Pool(a.procs, initializer=_init, initargs=(a.model, a.ours, a.rules)) as pool:
        res = pool.map(_game, jobs, chunksize=1)
    done = [x for x in res if x["win"] is not None]
    k, n = sum(x["win"] for x in done), len(done)
    lo, hi = wilson(k, n)

    def rate(xs):
        return round(sum(x["win"] for x in xs) / max(1, len(xs)), 3)

    dec = sum(x["decisions"] for x in res)
    out = {
        "model": a.model, "ours": a.ours, "opp": a.opp, "rules": a.rules, "n": n, "draws": len(res) - n,
        "rate": k / max(1, n), "lo": lo, "hi": hi,
        "first": rate([x for x in done if x["first"]]), "second": rate([x for x in done if not x["first"]]),
        "turns": round(float(np.mean([x["turns"] for x in res])), 1),
        "ms_per_decision": round(1000 * sum(x["dsecs"] for x in res) / max(1, dec), 1),
        "mismatch": sum(x["mismatch"] for x in res) / max(1, dec), "fallback": sum(x["fallback"] for x in res),
        "secs": round(time.time() - t0),
    }  # fmt: skip
    print(f"{a.model} ({a.ours}) vs catanatron {a.opp}, {a.rules} rules: {100 * out['rate']:.1f}% "
          f"({100 * lo:.1f}-{100 * hi:.1f}, n={n}, draws {out['draws']}; first {100 * out['first']:.0f}% "
          f"second {100 * out['second']:.0f}%)", flush=True)  # fmt: skip
    print(json.dumps(out), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f)


if __name__ == "__main__":
    main()
