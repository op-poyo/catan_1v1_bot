"""Suggest moves for a live Colonist game with our graph network."""

from __future__ import annotations

import os

import numpy as np
import torch

from ..external.jvstokes import E
from ..rl.hexplus import HexPlus
from .state import C2J, RES_NAME, TILE_NAME, ColonistGame, D, Info, Unsupported

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "models", "hexL.pt")
OBS_VERSION = 2
DEFAULT_SIMS = int(os.environ.get("CATAN_ADVISOR_SIMS", "200"))
# (lowest top-move confidence, share of the sims) as in rl.jvsearch.ADAPT: +3.6 points at equal average sims
ADAPT = ((0.0, 2.0), (0.5, 1.0), (0.99, 0.25), (0.999, 0.125))
ADAPTIVE = os.environ.get("CATAN_ADVISOR_ADAPT", "1") != "0"
# "plain": the net's top move for the second settlement, where search picks worse (54.0% per board pair, 300 pairs)
SETTLE2 = os.environ.get("CATAN_ADVISOR_SETTLE2", "plain")
LINE_KINDS = ("build_road", "build_settlement", "build_city")


_TILE_NODES = None


def _robber_effect(st: dict, tile: int, me: int, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Production the robber on ``tile`` blocks per resource (opponent's, ours) and whether it can steal."""
    global _TILE_NODES
    if _TILE_NODES is None:
        _TILE_NODES = E.topology()["tile_nodes"]
    blk = np.zeros((2, 5))
    touch = [False, False]
    res, num = int(st["tile_res"][tile]), int(st["tile_num"][tile])
    w = float(weights[num - 2]) if 2 <= num <= 12 and num != 7 else 0.0
    for v in _TILE_NODES[tile]:
        o = int(st["node_owner"][v])
        if o in (0, 1):
            touch[o] = True
            if 0 <= res < 5:
                blk[o, res] += w * int(st["node_level"][v])
    opp = 1 - me
    return blk[opp], blk[me], int(touch[opp] and int(np.sum(st[f"p{opp}_res"])) > 0)


def drop_dominated_robber(p: np.ndarray, st: dict, me: int) -> np.ndarray:
    """Moves a robber tile's share to a tile that is at least as good on every count: blocks as much of each of
    the opponent's resources, no more of ours, and steals if it does. Counted by both the tile's dice pips and
    the rolls left in the balanced-dice deck. The search sometimes picks such a tile when the values are close
    (about 7% of robber moves in self-play, against 2% for the net alone)."""
    acts = [a for a in np.flatnonzero(p > 0) if E.A_ROBBER <= a < E.A_BUYDEV]
    if len(acts) < 2:
        return p
    pips = np.array([6 - abs(7 - n) for n in range(2, 13)], np.float64)
    deck = np.asarray(st.get("dice_pairs_left", pips), np.float64) + 0.5
    eff = {a: [_robber_effect(st, a - E.A_ROBBER, me, w) for w in (pips, deck)] for a in acts}

    def beats(b, a):
        better = False
        for (o2, m2, s2), (o, m, s) in zip(eff[b], eff[a]):
            if (o2 < o).any() or (m2 > m).any() or s2 < s:
                return False
            better |= bool((o2 > o).any() or (m2 < m).any() or s2 > s)
        return better

    worse = {a for a in acts if any(beats(b, a) for b in acts)}
    p = p.copy()
    for a in worse:
        b = max((b for b in acts if b not in worse and beats(b, a)), key=lambda b: p[b])
        p[b] += p[a]
        p[a] = 0.0
    return p


def plain_settle2(st: dict) -> bool:
    return SETTLE2 == "plain" and st["phase"] == D.P_SETUP_SETTLE and int(st["setup_step"]) >= 2


class _Evaluator:
    """Our net as an evaluator for jvstokes's search (CPU, batched rows)."""

    obs_version = OBS_VERSION

    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def __call__(self, obs, mask, n):
        lg, v = self.net(torch.from_numpy(np.ascontiguousarray(obs[:n])))[:2]
        return lg.float().numpy(), v.float().numpy()


def main_line(tree: dict, player: int, first: int, max_len: int = 8, min_visits: int = 4) -> list[int]:
    """``player``'s own moves along the most-visited path of one search tree that starts with ``first``
    (dice nodes follow the likeliest roll)."""
    par, act, kind, who, vis = (tree[k] for k in ("parent", "action", "kind", "player", "visits"))
    children: dict[int, list[int]] = {}
    for k in range(1, len(par)):
        children.setdefault(int(par[k]), []).append(k)
    node, out = 0, []
    while len(out) < max_len and node in children:
        opts = children[node]
        if node == 0:
            opts = [k for k in opts if act[k] == first] or opts
        nxt = max(opts, key=lambda k: vis[k])
        if vis[nxt] < min_visits and node != 0:
            break
        if kind[node] == 1 and who[node] == player:
            out.append(int(act[nxt]))
        node = nxt
    return out


def _pct(v: float) -> int:
    return round(50 * (v + 1))


class Advisor:
    def __init__(self, model: str = DEFAULT_MODEL, top: int = 4, sims: int = DEFAULT_SIMS):
        ck = torch.load(model, map_location="cpu", weights_only=False)  # our own checkpoint (meta has numpy scalars)
        self.net = HexPlus(**ck["cfg"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.top = top
        self.sims = sims
        self._pool = None

    def budget(self, pmax: float) -> int:
        """Sims for a move the net is ``pmax`` sure of (``ADAPT``), or the fixed budget."""
        if not ADAPTIVE:
            return self.sims
        share = [m for c, m in ADAPT if pmax >= c][-1]
        return max(8, int(self.sims * share))

    def _search(self, g: E.Game, player: int, vp_belief=None, sims: int | None = None) -> dict:
        """jvstokes's search with our net: visit shares, searched value and the main line for ``player``."""
        from catan import search as S

        if self._pool is None:
            self._ev = _Evaluator(self.net)
            self._pool = S.SearchPool(1, S.SearchConfig(sims=self.sims, threads=1, obs_version=OBS_VERSION))
        pool = self._pool
        sims = sims or self.sims
        if pool.config.sims != sims:
            pool.configure(S.SearchConfig(sims=sims, threads=1, obs_version=OBS_VERSION))
        pool.set_vp_belief(0, vp_belief)
        pool.set_root(0, g, player)
        pool.run(self._ev)
        r, st = pool.result(0), pool.stats(0)
        trees = [pool.tree(0, w) for w in range(max(1, int(st["worlds"])))]
        trees = [t for t in trees if t is not None and len(t["visits"])]
        best = max(trees, key=lambda t: int(t["visits"][0]), default=None)
        return {
            "p": r["policy"].astype(np.float64),
            "v": float(st["root_search_value"]),
            "line": main_line(best, player, int(r["action"])) if best is not None else [],
            "sims": int(st["sims"]),
        }

    @torch.no_grad()
    def _scores(self, g: E.Game, player: int, only: range | None = None):
        obs = g.obs(player, version=OBS_VERSION)[None].astype(np.float32)
        jm = g.legal().astype(bool)
        if only is not None:
            keep = np.zeros_like(jm)
            keep[only] = True
            jm &= keep
        logits, v = self.net(torch.from_numpy(obs))[:2]
        logits = logits.float().masked_fill(~torch.from_numpy(jm[None]), -1e9)
        return torch.softmax(logits, -1)[0].numpy(), float(v.float()[0]), jm

    def advise(self, game: ColonistGame) -> dict:
        self._belief = None
        out = self._advise(game)
        if game.ready:
            try:
                out["opp"] = game.opp_info(self._belief)
            except Exception as e:  # the advice still stands without the tracker
                out["opp_error"] = str(e)
        return out

    def _advise(self, game: ColonistGame) -> dict:
        out = {"ok": False, "warnings": game.warnings() if game.ready else [], "notes": []}
        try:
            st, notes = game.build()
        except Info as e:
            out.update(ok=True, win=None, my_turn=game.turn_col == game.me, moves=[{"p": 100.0, "text": str(e)}])
            return out
        except Unsupported as e:
            out["error"] = str(e)
            return out
        out["notes"] = notes
        out["my_turn"] = st["decision"] == game.seat(game.me)
        cfg = D.engine_config(game.rules())
        g = E.Game(seed=0, config=cfg)
        g.set_state(st)
        only = {"yop": range(E.A_YOP, E.A_MONO), "mono": range(E.A_MONO, E.A_ROLL)}.get(game.special)
        dec = int(st["decision"])
        p, v, jm = self._scores(g, dec, only)
        codec = D.ActionCodec(game.bmap)
        self._belief = self._vp_belief(game, g)
        if self.sims > 0 and only is None and st["phase"] != D.P_DISCARD and jm.sum() > 1 and not plain_settle2(st):
            sr = self._search(g, dec, self._belief, self.budget(float(p.max())))
            p, v = sr["p"], sr["v"]
            out["sims"] = sr["sims"]
            out["line"] = [d for d in (self.describe(game, codec.encode(a), a) for a in sr["line"])
                           if d["kind"] in LINE_KINDS]  # fmt: skip
        if st["phase"] == D.P_ROBBER:
            p = drop_dominated_robber(p, g.state(), dec)
        me_decides = out["my_turn"]
        out["win"] = _pct(v if me_decides else -v)
        if st["phase"] == D.P_DISCARD:
            moves = [self._discard(g, dec, int(st["discard_left"][dec]))]
        else:
            order = np.argsort(-p)[: self.top]
            moves = []
            for a in order:
                if not jm[a] or p[a] <= 0:
                    break
                j = int(a)
                moves.append({"p": round(float(p[a]) * 100, 1), **self.describe(game, codec.encode(j), j)})
        out["moves"] = moves
        out["legal_mismatch"] = self._check_legal(game, st, jm)
        out["trades"] = self._trades(game, st, cfg, dec)
        out["ok"] = True
        return out

    def _trades(self, game: ColonistGame, st: dict, cfg, dec: int) -> list[dict]:
        """Your win chance if each open player trade goes through, against now (the net's value of both
        positions with the same side to move; the net was trained without player trades)."""
        offers = ((game.gs.get("tradeState") or {}).get("activeOffers")) or {}
        me, op = game.seat(game.me), game.seat(game.opp)
        sign = 1 if dec == me else -1
        g = E.Game(seed=0, config=cfg)
        g.set_state(st)
        base = sign * self._scores(g, dec)[1]
        out = []
        for o in offers.values():
            if not isinstance(o, dict) or "offeredResources" not in o or o.get("creator") is None:
                continue
            give, get = np.zeros(5, np.int64), np.zeros(5, np.int64)
            mine = int(o["creator"]) == game.me
            for c in o.get("offeredResources") or []:
                (give if mine else get)[C2J[int(c)]] += 1
            for c in o.get("wantedResources") or []:
                (get if mine else give)[C2J[int(c)]] += 1
            st2 = dict(st)
            st2[f"p{me}_res"] = st[f"p{me}_res"] - give + get
            st2[f"p{op}_res"] = st[f"p{op}_res"] + give - get
            names = lambda a: " + ".join(f"{int(a[r])} {RES_NAME[r]}" for r in range(5) if a[r]) or "nothing"  # noqa: E731
            text = f"{'Your offer' if mine else 'Opponent offers'}: you give {names(give)}, get {names(get)}"
            if (st2[f"p{me}_res"] < 0).any() or (st2[f"p{op}_res"] < 0).any():
                out.append({"text": text, "error": "not enough cards"})
                continue
            g2 = E.Game(seed=0, config=cfg)
            g2.set_state({k: (np.asarray(x, np.int32) if k.endswith("_res") else x) for k, x in st2.items()})
            after = sign * self._scores(g2, dec)[1]
            out.append({"text": text, "accept": _pct(after), "decline": _pct(base), "delta": _pct(after) - _pct(base)})
        return out

    def advise_vinco(self, game) -> dict:
        """Advice for a VINCO game tracked by ``vinco.VincoGame`` (same reply shape as ``advise``)."""
        from .vinco import describe

        out = {"ok": False, "warnings": [], "notes": []}
        if not game.ready:
            out["error"] = "waiting for a VINCO game (open or reload the game page)"
            return out
        ad = game.adapter
        view, tr = ad.view, ad.tracker
        out["notes"] = list(tr.notes)
        if view.get("winner") is not None:
            out.update(ok=True, win=None, my_turn=False, moves=[{"p": 100.0, "text": "Game over"}])
            return out
        st = ad.state()
        g = E.Game(seed=0, config=D.engine_config(tr.rules, ad.balanced))
        g.set_state(st)
        dec, human = int(st["decision"]), int(tr.human)
        out["my_turn"] = dec == human
        p, v, jm = self._scores(g, dec)
        if out["my_turn"]:
            chk = ad.legal(g)
            if chk.mask.any():
                jm &= chk.mask
            if not chk.ok:
                out["legal_mismatch"] = ["engine and VINCO disagree on the legal moves"]
        if self.sims > 0 and st["phase"] != D.P_DISCARD and jm.sum() > 1 and not plain_settle2(st):
            sr = self._search(g, dec, ad.vp_belief(g) if out["my_turn"] else None, self.budget(float(p.max())))
            p, v = sr["p"], sr["v"]
            out["sims"] = sr["sims"]
            out["line"] = [d for d in (describe(st, a) for a in sr["line"]) if d["kind"] in LINE_KINDS]
        out["win"] = _pct(v if out["my_turn"] else -v)
        if st["phase"] == D.P_DISCARD:
            moves = [self._discard(g, dec, int(st["discard_left"][dec]))]
        else:
            moves = []
            for a in np.argsort(-np.where(jm, p, -1.0))[: self.top]:
                if not jm[a] or p[a] <= 0:
                    break
                moves.append({"p": round(float(p[a]) * 100, 1), "action": int(a), **describe(st, int(a))})
        out["moves"] = moves
        out.setdefault("legal_mismatch", [])
        out["ok"] = True
        return out

    @staticmethod
    def _vp_belief(game: ColonistGame, g: E.Game):
        """Odds of how many of the opponent's hidden dev cards are VP cards, from how long each went unplayed."""
        from catan import vp_belief as B

        return B.game_belief(g, game.seat(game.me), B.card_ages(game.opp_dev_events))

    def _discard(self, g: E.Game, player: int, n: int) -> dict:
        """Colonist discards all cards at once; the engine one at a time, so chain the model's picks."""
        g = g.clone()
        cards = np.zeros(5, np.int64)
        for _ in range(n):
            if g.phase != D.P_DISCARD or g.decision != player:
                break
            p, _, _ = self._scores(g, player)
            a = int(np.argmax(p))
            cards[a - E.A_DISCARD] += 1
            g.apply(a)
        text = "Discard " + ", ".join(f"{int(c)} {RES_NAME[r]}" for r, c in enumerate(cards) if c)
        return {"p": 100.0, "kind": "discard", "text": text}

    def _check_legal(self, game: ColonistGame, st: dict, jm: np.ndarray) -> list[str]:
        """Compare the engine's legal settlement/road spots with the ones Colonist highlights."""
        bad = []
        if st["phase"] == D.P_SETUP_SETTLE and game.legal_corners:
            eng = {int(game.bmap.node_inv[a - E.A_SETTLE]) for a in np.flatnonzero(jm) if E.A_SETTLE <= a < E.A_CITY}
            if eng != set(game.legal_corners):
                bad.append("settlement spots differ from Colonist's")
        if st["phase"] == D.P_SETUP_ROAD and game.legal_edges:
            eng = {int(game.bmap.edge_inv[a - E.A_ROAD]) for a in np.flatnonzero(jm) if E.A_ROAD <= a < E.A_ROBBER}
            if eng != set(game.legal_edges):
                bad.append("road spots differ from Colonist's")
        if st["phase"] == D.P_ROBBER and game.legal_tiles:
            eng = {int(game.bmap.tile_inv[a - E.A_ROBBER]) for a in np.flatnonzero(jm) if E.A_ROBBER <= a < E.A_BUYDEV}
            if eng != set(game.legal_tiles):
                bad.append("robber tiles differ from Colonist's")
        return bad

    @staticmethod
    def _tiles_of_corner(game: ColonistGame, corner: int) -> str:
        ms = game.gs["mapState"]
        c = ms["tileCornerStates"][str(corner)]
        q, r, z = c["x"], c["y"], c["z"]
        cells = [(q, r), (q, r - 1), (q + 1, r - 1)] if z == 0 else [(q, r), (q, r + 1), (q - 1, r + 1)]
        names = []
        for h in ms["tileHexStates"].values():
            if (h["x"], h["y"]) in cells:
                names.append(f"{h['diceNumber']} {TILE_NAME[h['type']]}" if h["type"] else "desert")
        return " / ".join(names) or "coast"

    def describe(self, game: ColonistGame, act: dict, j: int) -> dict:
        k, args = act["kind"], act["args"]
        hl = {}
        if k in ("build_settlement", "build_city"):
            text = f"{'Settlement' if k == 'build_settlement' else 'City'} at {self._tiles_of_corner(game, args[0])}"
            hl = {"corner": args[0]}
        elif k == "build_road":
            a, b = game.board()["edge_nodes"][args[0]]
            text = f"Road between {self._tiles_of_corner(game, a)} and {self._tiles_of_corner(game, b)}"
            hl = {"edge": args[0], "corners": [a, b]}
        elif k == "move_robber":
            h = game.gs["mapState"]["tileHexStates"][str(args[0])]
            text = f"Robber to {h['diceNumber']} {TILE_NAME[h['type']]}" if h["type"] else "Robber to desert"
            hl = {"tile": args[0]}
        elif k == "bank_trade":
            text = f"Bank trade: give {RES_NAME[args[0]]}, get {RES_NAME[args[1]]}"
        elif k == "play_year_of_plenty":
            text = "Year of Plenty: " + " + ".join(RES_NAME[r] for r in args)
        elif k == "play_monopoly":
            text = f"Monopoly on {RES_NAME[args[0]]}"
        elif k == "discard":
            text = "Discard"
        else:
            text = {
                "buy_dev": "Buy development card", "play_knight": "Play Knight", "roll": "Roll dice",
                "play_road_building": "Play Road Building", "end_turn": "End turn",
            }.get(k, k)  # fmt: skip
        return {"kind": k, "text": text, "action": j, **hl}
