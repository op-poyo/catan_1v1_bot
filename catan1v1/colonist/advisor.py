"""Suggest moves for a live Colonist game with our graph network."""

from __future__ import annotations

import os
import warnings

import numpy as np
import torch

from ..bots.finish import after_roll_line, win_line
from ..core import engine as E
from ..rl.hexplus import HexPlus
from ..rl.robber import drop_dominated_robber
from .review import MIN_VISITS
from .state import C2J, COSTS, RES_NAME, TILE_NAME, ColonistGame, D, Info, Unsupported

DEFAULT_MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "models", "net_a4.pt")
OBS_VERSION = 2
# root values over their true range, not min-max over the moves tried (qatanmatch: 1,024 sims 57.2% vs 256 sims
# without it, 200 pairs; 51.2% without it at both)
Q_SPAN = dict(q_span=2.0, c_scale=0.3)
DEFAULT_SIMS = int(os.environ.get("CATAN_ADVISOR_SIMS", "200"))
# (lowest top-move confidence, share of the sims) as in rl.jvsearch.ADAPT: +3.6 points at equal average sims
ADAPT = ((0.0, 2.0), (0.5, 1.0), (0.99, 0.25), (0.999, 0.125))
ADAPTIVE = os.environ.get("CATAN_ADVISOR_ADAPT", "1") != "0"
# "plain": the net's top move for the second settlement. It beat search there at 256 sims (54.0% per board pair),
# but search at 2048 sims on all setup moves beat that in turn (52.3%, 1200 pairs), so setup is searched (KEY_SIMS)
SETTLE2 = os.environ.get("CATAN_ADVISOR_SETTLE2", "search")
KEY_PHASES = (D.P_SETUP_SETTLE, D.P_SETUP_ROAD, D.P_ROBBER)
KEY_SIMS = int(os.environ.get("CATAN_ADVISOR_KEY_SIMS", "8"))
MAX_SIMS = 2000
OPTION_SIMS = int(os.environ.get("CATAN_ADVISOR_OPTION_SIMS", "48"))  # re-scoring build options
ROAD_VISITS = 128  # a settlement's road search is reused once it has this many visits
# What a plan shows: builds, and the trades, dev-card buys and plays (and robber moves) on the way to them.
LINE_KINDS = ("build_road", "build_settlement", "build_city", "bank_trade", "buy_dev", "play_knight", "move_robber",
              "play_monopoly", "play_year_of_plenty", "play_road_building")  # fmt: skip


def steps(moves) -> list[dict]:
    """A winning line as the steps to play, one per action (discards on the way through a 7 can't be named)."""
    return [{"kind": d["kind"], "text": d["text"]} for d in moves if d["kind"] != "discard"]


def plain_settle2(st: dict) -> bool:
    return SETTLE2 == "plain" and st["phase"] == D.P_SETUP_SETTLE and int(st["setup_step"]) >= 2


class _Evaluator:
    """Our net as an evaluator for our search (CPU, batched rows)."""

    obs_version = OBS_VERSION

    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def __call__(self, obs, mask, n):
        lg, v = self.net(torch.from_numpy(np.ascontiguousarray(obs[:n])))[:2]
        return lg.float().numpy(), v.float().numpy()


def main_line(tree: dict, player: int, first: int, max_len: int = 12, min_visits: int = 4) -> list[int]:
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


def follow_ups(trees: list[dict], player: int, n: int) -> dict[int, np.ndarray]:
    """For each first move, the visits of ``player``'s next moves right after it (e.g. the setup road after a
    settlement), summed over the worlds' search trees."""
    out: dict[int, np.ndarray] = {}
    for t in trees:
        par, act, kind, who, vis = (t[k] for k in ("parent", "action", "kind", "player", "visits"))
        par = par.copy()
        par[0] = -1
        for node in np.flatnonzero(par == 0):
            if kind[node] == 1 and who[node] == player:
                kids = np.flatnonzero(par == node)
                np.add.at(out.setdefault(int(act[node]), np.zeros(n)), act[kids], vis[kids])
    return out


class Cancelled(Exception):
    """Raised inside a search when the position it's for is no longer current."""


def own_line(trees: list[dict], player: int, first: int) -> list[int]:
    """``main_line`` from ``first``, in the world tree that searched ``first`` most ([] if none did)."""
    best, most = None, 0
    for t in trees:
        kids = np.flatnonzero((t["parent"] == 0) & (t["action"] == first))
        kids = kids[kids > 0]
        if len(kids) and int(t["visits"][kids].max()) > most:
            best, most = t, int(t["visits"][kids].max())
    return main_line(best, player, first) if best is not None else []


_TOPO = None


def _road_dist(st: dict, seat: int) -> np.ndarray:
    """Roads ``seat`` still needs to reach each corner (99: cut off), around the opponent's buildings."""
    global _TOPO
    if _TOPO is None:
        en = E.topology()["edge_nodes"]
        _TOPO = [[] for _ in range(E.NUM_NODES)]
        for e, (x, y) in enumerate(en):
            _TOPO[x].append((y, e))
            _TOPO[y].append((x, e))
    owner, road = np.asarray(st["node_owner"]), np.asarray(st["edge_owner"])
    dist = np.full(E.NUM_NODES, 99)
    todo = [n for n in range(E.NUM_NODES) if owner[n] != 1 - seat
            and (owner[n] == seat or any(road[e] == seat for _, e in _TOPO[n]))]  # fmt: skip
    dist[todo] = 0
    for u in todo:  # breadth-first: ``todo`` grows as corners are reached
        for v, e in _TOPO[u]:
            if road[e] < 0 and owner[v] != 1 - seat and dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                todo.append(v)
    return dist


def useful_road(before: dict, after: dict, seat: int) -> bool:
    """A road that brings an open settlement spot (within three roads) closer, or lengthens a road of 4+ toward
    longest road; not one that runs into the opponent's pieces and opens nothing."""
    if after[f"p{seat}_road_len"] > before[f"p{seat}_road_len"] and after[f"p{seat}_road_len"] >= 4:
        return True
    d0, d1 = _road_dist(before, seat), _road_dist(after, seat)
    owner = np.asarray(before["node_owner"])
    free = [n for n in range(E.NUM_NODES) if owner[n] < 0 and all(owner[v] < 0 for v, _ in _TOPO[n])]
    return any(d1[n] < d0[n] <= 3 for n in free)


def _certain(a: int) -> bool:
    """Moves with no dice or card luck in them (builds, setup pieces, bank trades, end turn)."""
    return a < E.A_ROBBER or a == E.A_END or E.A_TRADE <= a < E.A_KNIGHT


def _pct(v: float) -> int:
    return round(50 * (v + 1))


class _OrtEvaluator(_Evaluator):
    """The same net exported to ONNX Runtime: the same outputs (to float rounding), about twice as fast on a CPU."""

    def __init__(self, net):
        import io

        import onnxruntime as ort

        g = E.Game(seed=0)
        x = torch.from_numpy(np.stack([g.obs(0, version=OBS_VERSION)] * 16).astype(np.float32))
        buf, axes = io.BytesIO(), {"obs": {0: "b"}, "logits": {0: "b"}, "value": {0: "b"}}
        with warnings.catch_warnings():  # tracer notes about shapes that are fixed by the board
            warnings.simplefilter("ignore")
            torch.onnx.export(net, (x,), buf, input_names=["obs"], output_names=["logits", "value"],
                              dynamic_axes=axes, opset_version=17, dynamo=False)  # fmt: skip
        self.session = ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])
        ref, got = net(x)[0].detach().numpy(), self.session.run(None, {"obs": x.numpy()})[0]
        if not np.allclose(ref, got, atol=1e-3):
            raise RuntimeError("ONNX export differs from the net")

    def __call__(self, obs, mask, n):
        lg, v = self.session.run(None, {"obs": np.ascontiguousarray(obs[:n], dtype=np.float32)})
        return lg, v


def evaluator(net) -> _Evaluator:
    """ONNX Runtime when it's installed (CATAN_ADVISOR_ORT=0 to turn it off), else torch."""
    if os.environ.get("CATAN_ADVISOR_ORT", "1") != "0":
        try:
            return _OrtEvaluator(net)
        except Exception:  # not installed, or the export failed: torch gives the same answers, just slower
            pass
    return _Evaluator(net)


class Advisor:
    def __init__(self, model: str = DEFAULT_MODEL, top: int = 4, sims: int = DEFAULT_SIMS):
        ck = torch.load(model, map_location="cpu", weights_only=False)  # our own checkpoint (meta has numpy scalars)
        self.net = HexPlus(**ck["cfg"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.top = top
        self.sims = sims
        self._pool = self._opt_pool = self._ev = None
        # searches done ahead of time, by (position, sims): the road under a searched settlement, and positions we
        # are likely to face next, searched while the opponent thinks (``ponder``)
        self._ready: dict[tuple[bytes, int], dict] = {}
        self._last: dict | None = None
        self.quick = False  # the net's instant answer: no search, so it is ready at once
        self.stop = lambda: False  # True: abandon the search in progress (raises ``Cancelled``)
        self.status: dict = {}  # progress of the search in progress: {"done", "of"}

    def budget(self, pmax: float, key: bool = False) -> int:
        """Sims for a move the net is ``pmax`` sure of (``ADAPT``), or the fixed budget. Robber and setup moves
        (``key``) get ``KEY_SIMS`` times the budget: 2048 sims there scored 53.7% per board pair for robber moves
        and 52.3% for setup moves against 256 (setupmatch, sunXL2)."""
        if key:
            return min(MAX_SIMS, self.sims * KEY_SIMS)
        if not ADAPTIVE:
            return self.sims
        share = [m for c, m in ADAPT if pmax >= c][-1]
        return max(8, int(self.sims * share))

    def _search(self, g: E.Game, player: int, vp_belief=None, sims: int | None = None) -> dict:
        """Our search with the net: visit shares, searched value and the main line for ``player``."""
        from ..core import search as S

        if self._pool is None:
            if self._ev is None:
                self._ev = evaluator(self.net)
            self._pool = S.SearchPool(
                1, S.SearchConfig(sims=self.sims, threads=1, gumbel_scale=0.0, obs_version=OBS_VERSION, **Q_SPAN)
            )
        pool = self._pool
        sims = sims or self.sims
        if pool.config.sims != sims:
            pool.configure(S.SearchConfig(sims=sims, threads=1, gumbel_scale=0.0, obs_version=OBS_VERSION, **Q_SPAN))
        pool.set_vp_belief(0, vp_belief)
        pool.set_root(0, g, player)
        self.status = {"done": 0, "of": sims, "stage": "move"}
        pool.run(self._ev, self._tick)
        r, st = pool.result(0), pool.stats(0)
        trees = [pool.tree(0, w) for w in range(max(1, int(st["worlds"])))]
        trees = [t for t in trees if t is not None and len(t["visits"])]
        best = max(trees, key=lambda t: int(t["visits"][0]), default=None)
        return {
            "p": r["policy"].astype(np.float64),
            # a forced move (one legal action) isn't searched; its searched value is then 0, so use the net's
            "v": float(st["root_search_value"]) if st["sims"] else self._scores(g, player)[1],
            "line": main_line(best, player, int(np.argmax(r["policy"]))) if best is not None else [],
            # each top move's own main line (in setup: the second settlement it pairs with)
            "lines": {int(a): own_line(trees, player, int(a)) for a in np.argsort(-r["policy"])[: self.top]},
            "sims": int(st["sims"]),
            "trees": trees,
            "q": r["q"],
            "visits": r["visits"],
        }

    @torch.no_grad()
    def _scores(self, g: E.Game, player: int, only: range | None = None):
        obs = g.obs(player, version=OBS_VERSION)[None].astype(np.float32)
        jm = g.legal().astype(bool)
        if only is not None:
            keep = np.zeros_like(jm)
            keep[only] = True
            jm &= keep
        logits, v = self._net(obs)
        logits = np.where(jm, logits[0].astype(np.float64), -np.inf)
        p = np.exp(logits - logits.max())
        return p / p.sum(), float(v[0]), jm

    def _net(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The net's move logits and values for a batch of observations (ONNX Runtime when available)."""
        if self._ev is None:
            self._ev = evaluator(self.net)
        lg, v = self._ev(obs, None, len(obs))
        return np.asarray(lg), np.asarray(v, np.float64).reshape(-1)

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
        lines: dict[int, list[int]] = {}
        dec = int(st["decision"])
        p, v, jm = self._scores(g, dec, only)
        codec = D.ActionCodec(game.bmap)
        self._belief = self._vp_belief(game, g)
        wl = q = visits = None
        if out["my_turn"] and game.special != "mono":
            wl = win_line(g, first=only) or (after_roll_line(g) if only is None else None)
        if wl:
            p, v = np.zeros_like(p), 1.0
            p[wl[0]] = 1.0
            out["line"] = self._line(game, codec, wl)
            out["winning"] = True
            out["steps"] = steps(self.describe(game, codec.encode(int(x)), int(x)) for x in wl)
        elif (hit := self._ready.get((g.obs(dec, version=OBS_VERSION).tobytes(), self.sims))) is not None:
            p = hit["p"] / hit["p"].sum()  # searched ahead of time: no need to wait for it again
            v = v if hit["v"] is None else hit["v"]
            out["sims"], out["ready"] = hit["sims"], True
            q, visits = hit.get("q"), hit.get("visits")
            out["line"] = self._line(game, codec, hit["line"])
            lines = hit.get("lines", {})
        elif self.quick and self.sims > 0:
            out["quick"] = True
        elif self.sims > 0 and only is None and st["phase"] != D.P_DISCARD and jm.sum() > 1 and not plain_settle2(st):
            key = st["phase"] in KEY_PHASES
            sr = self._search(g, dec, self._belief, self.budget(float(p.max()), key))
            p, v, q, visits = sr["p"], sr["v"], sr["q"], sr["visits"]
            out["sims"] = sr["sims"]
            out["line"] = self._line(game, codec, sr["line"])
            lines = sr["lines"]
            if st["phase"] == D.P_SETUP_SETTLE:
                self._keep_roads(g, dec, sr["trees"], len(p))
        if st["phase"] == D.P_ROBBER:
            p = drop_dominated_robber(p, g.state(), dec)
        if not self.quick:
            self._last = {"g": g, "me": game.seat(game.me), "p": p, "belief": self._belief, "phase": st["phase"],
                          "q": q, "visits": visits}  # fmt: skip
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
                if q is not None and visits is not None and visits[a] >= MIN_VISITS:
                    moves[-1]["win"] = _pct(float(q[a]) if me_decides else -float(q[a]))
                if st["phase"] == D.P_SETUP_SETTLE and len(lines.get(j, [])) > 1:
                    moves[-1]["line"] = self._line(game, codec, lines[j])
            if wl and moves:
                moves[0]["wins"] = True
        out["moves"] = moves
        if st["phase"] == D.P_PRE_ROLL:
            out["roll"] = self._roll_values(g, dec)
        if out["my_turn"] and st["phase"] in (D.P_PRE_ROLL, D.P_MAIN) and only is None:
            out["options"] = self._options(game, codec, st, cfg, dec, search=not self.quick)
            opp = 1 - dec
            out["threats"] = [r for r in self._options(game, codec, st, cfg, opp, search=False, first=200)
                              if r["kind"] != "Dev card"]  # fmt: skip
            mine = {b.get("corner") for r in out["options"] if r["kind"] == "Settlement" for b in r.get("best", [])}
            for r in out["threats"]:
                for b in r.get("best", []):
                    b["contested"] = r["kind"] == "Settlement" and b.get("corner") in mine
        out["legal_mismatch"] = self._check_legal(game, st, jm)
        out["trades"] = self._trades(game, st, cfg, dec)
        out["ok"] = True
        return out

    def _keep_roads(self, g: E.Game, dec: int, trees: list[dict], n: int, min_visits: int = ROAD_VISITS) -> None:
        """Remember the road searched under each well-searched settlement, so the road advice is instant once the
        settlement is placed."""
        for a, road in follow_ups(trees, dec, n).items():
            if road.sum() >= min_visits:
                h = g.clone()
                h.apply(a)
                if h.decision == dec and h.state()["phase"] == D.P_SETUP_ROAD:
                    key = (h.obs(dec, version=OBS_VERSION).tobytes(), self.sims)
                    self._store(key, {"p": road, "v": None, "line": [], "sims": int(road.sum())})

    def warm(self) -> None:
        """Build the net's runtime and the search pools now (about 2 s), so the first advice isn't held up."""
        g = E.Game(seed=0)
        self._net(g.obs(g.decision, version=OBS_VERSION)[None].astype(np.float32))
        self._search(g, g.decision, sims=16)
        self._search_values([g.clone() for _ in range(16)])
        self.status = {}

    def _tick(self, rows: int) -> None:
        if self.stop():
            raise Cancelled
        self.status["done"] = rows

    def _store(self, key: tuple[bytes, int], entry: dict) -> None:
        self._ready[key] = entry
        while len(self._ready) > 64:
            self._ready.pop(next(iter(self._ready)))

    def ponder(self) -> int:
        """Follow the likeliest moves (no luck involved) from the last position advised to our next decision, or
        on our pre-roll the position after a 7, and search it now, so its advice is ready when it comes. The
        number of positions searched."""
        last, done = self._last, 0
        if last is None or self.sims <= 0:
            return 0
        g, me, p = last["g"], last["me"], last["p"]
        starts = [(int(a), None) for a in np.argsort(-p)[: 1 if g.decision == me else 2] if p[a] >= 0.2]
        if g.decision == me and last["phase"] == D.P_PRE_ROLL:
            starts = [(E.A_ROLL, 7)]  # rolling a 7
        for a, outcome in starts:
            h = g.clone()
            for _ in range(10):
                if outcome is not None:
                    if not h.apply_outcome(a, outcome):
                        break
                    outcome = None
                elif _certain(a):
                    h.apply(a)
                else:
                    break
                if h.over or h.decision == me:
                    break
                seen = self._ready.get((h.obs(h.decision, version=OBS_VERSION).tobytes(), self.sims))
                a = int(np.argmax(seen["p"] if seen is not None else self._scores(h, h.decision)[0]))
            if h.over or h.decision != me:
                continue
            key = (h.obs(me, version=OBS_VERSION).tobytes(), self.sims)
            st = h.state()
            q, _, jm = self._scores(h, me)
            if key in self._ready or st["phase"] == D.P_DISCARD or jm.sum() <= 1 or plain_settle2(st) or win_line(h):
                continue
            sr = self._search(h, me, last["belief"], self.budget(float(q.max()), st["phase"] in KEY_PHASES))
            self._store(key, {k: sr[k] for k in ("p", "v", "line", "lines", "sims", "q", "visits")})
            if st["phase"] == D.P_SETUP_SETTLE:
                self._keep_roads(h, me, sr["trees"], len(q))
            done += 1
        return done

    def _search_values(self, games: list, sims: int = OPTION_SIMS) -> list[float]:
        """Short searches of several positions at once (one batched net call per step): each one's searched value
        for its own player to move."""
        from ..core import search as S

        if not games:
            return []
        if self._ev is None:
            self._ev = evaluator(self.net)
        pool = self._opt_pool
        if pool is None or pool.n < len(games):
            pool = self._opt_pool = S.SearchPool(
                max(16, len(games)), S.SearchConfig(sims=sims, threads=1, gumbel_scale=0.0, obs_version=OBS_VERSION)
            )
        for i in range(pool.n):
            if i < len(games):
                pool.set_vp_belief(i, None)
                pool.set_root(i, games[i], games[i].decision)
            else:
                pool.deactivate(i)
        self.status = {"done": 0, "of": sims * len(games), "stage": "options"}
        pool.run(self._ev, self._tick)
        out = []
        for i, g in enumerate(games):
            st = pool.stats(i)
            out.append(float(st["root_search_value"]) if st["sims"] else self._scores(g, int(g.decision))[1])
        return out

    def _value(self, games: list, seat: int, search: bool = False) -> np.ndarray:
        """Each position's value in [-1, 1] for ``seat``: the net's, or a short search's (``OPTION_SIMS``)."""
        v, rest = np.zeros(len(games)), []
        for i, h in enumerate(games):
            if h.over:
                v[i] = 1.0 if h.winner == seat else -1.0
            else:
                rest.append(i)
        if search and self.sims > 0:
            for i, x in zip(rest, self._search_values([games[i] for i in rest])):
                v[i] = x if games[i].decision == seat else -x
        elif rest:
            obs = np.stack([games[i].obs(games[i].decision) for i in rest]).astype(np.float32)
            x = self._net(obs)[1]
            for i, xv in zip(rest, x):
                v[i] = xv if games[i].decision == seat else -xv
        return v

    @staticmethod
    def _afford(st: dict, seat: int, cost) -> dict:
        """``st`` with ``seat`` to move in its main phase, holding at least ``cost``."""
        res = np.asarray(st[f"p{seat}_res"], np.int64)
        return {**st, f"p{seat}_res": np.maximum(res, cost).astype(np.int32), "phase": D.P_MAIN, "cur": seat,
                "decision": seat}  # fmt: skip

    @staticmethod
    def _trade_plan(res, cost, ratio) -> str:
        """Bank or port trades that cover the missing cards from cards the build doesn't use ("" if none can)."""
        res, cost, ratio = (np.asarray(x, np.int64) for x in (res, cost, ratio))
        spare, steps = res - np.minimum(res, cost), {}
        for r in np.flatnonzero(cost > res):
            for _ in range(int(cost[r] - res[r])):
                gives = [k for k in range(5) if k != r and spare[k] >= ratio[k]]
                if not gives:
                    return ""
                k = max(gives, key=lambda k: spare[k] - ratio[k])
                spare[k] -= ratio[k]
                steps[(k, r)] = steps.get((k, r), 0) + 1
        return ", ".join(f"{n * int(ratio[k])} {RES_NAME[k]} → {n} {RES_NAME[r]}" for (k, r), n in steps.items())

    def _options(self, game: ColonistGame, codec, st: dict, cfg, seat: int, top: int = 3, search: bool = True,
                 first: int = 100) -> list[dict]:  # fmt: skip
        """Best spots for each kind of build for ``seat``, as if it had the cards now: its win chance after building
        there (``win``, the builder still to move), the cards it's missing and how bank trades could cover them.
        Candidates are ranked by the net, and the top ones re-scored by a short search (``search``). Each spot
        gets a ghost index ``i`` from ``first`` on."""
        out, pending, n_ghost = [], [], first
        res = np.asarray(st[f"p{seat}_res"], np.int64)
        ratio = st[f"p{seat}_ratio"]
        for kind, key, lo, hi in (("Settlement", "settlement", E.A_SETTLE, E.A_CITY),
                                  ("City", "city", E.A_CITY, E.A_ROAD), ("Road", "road", E.A_ROAD, E.A_ROBBER),
                                  ("Dev card", "dev card", E.A_BUYDEV, E.A_BUYDEV + 1)):  # fmt: skip
            cost = np.array(COSTS[key])
            need = np.maximum(cost - res, 0)
            row = {"kind": kind, "need": ", ".join(f"{int(n)} {RES_NAME[r]}" for r, n in enumerate(need) if n)}
            if need.any():
                row["trade"] = self._trade_plan(res, cost, ratio)
            st2 = self._afford(st, seat, cost)
            g = E.Game(seed=0, config=cfg)
            g.set_state(st2)
            acts = [int(a) for a in np.flatnonzero(g.legal()) if lo <= a < hi]
            if kind == "Dev card":
                if acts:
                    codes, probs = g.chance_outcomes(E.A_BUYDEV)
                    after = []
                    for c in codes:
                        h = g.clone()
                        h.apply_outcome(E.A_BUYDEV, int(c))
                        after.append(h)
                    v = self._value(after, seat)
                    win = _pct(float(probs @ v) / float(probs.sum()))
                    row["best"] = [{"text": "Buy a development card", "win": win}]
                    out.append(row)
                continue
            target = None
            if not acts and kind == "Settlement":
                target = self._settle_targets(st2, cfg, seat)
                if not target:
                    row["none"] = "no open spot within two roads"
                    out.append(row)
                    continue
                games = [g, *(t[1] for t in target)]
                acts = [E.A_SETTLE + t[0] for t in target]
                row["target"] = True
            elif not acts:
                row["none"] = "no settlement to upgrade" if kind == "City" else "no road spot"
                out.append(row)
                continue
            else:
                games, kept = [g], []
                for a in acts:
                    h = g.clone()
                    h.apply(a)
                    if kind == "Road" and not useful_road(st2, h.state(), seat):
                        continue
                    games.append(h)
                    kept.append(a)
                acts = kept
                if not acts:
                    row["none"] = "no road gets closer to an open spot or longest road"
                    out.append(row)
                    continue
            v = self._value(games, seat)
            order = list(np.argsort(-v[1:])[: top + 1])
            pending.append((row, games, v.copy(), order, acts, target))
            out.append(row)
        if search and self.sims > 0:  # re-score every kind's top candidates in one batched search
            picks = [(j, k) for j, (_, _, _, order, _, _) in enumerate(pending) for k in order]
            sv = self._value([pending[j][1][k + 1] for j, k in picks], seat, search=True)
            for (j, k), x in zip(picks, sv):
                pending[j][2][k + 1] = x
        for row, _games, v, order, acts, target in pending:
            order = sorted(order, key=lambda k: -v[k + 1])
            row["best"] = []
            for k in order[:top]:
                a = acts[k]
                b = {**self.describe(game, codec.encode(a), a), "win": _pct(v[k + 1]), "i": n_ghost}
                if target:
                    b["roads"] = target[k][2]
                n_ghost += 1
                row["best"].append(b)
        return out

    @staticmethod
    def _settle_targets(st: dict, cfg, seat: int, reach: int = 2) -> list[tuple]:
        """No settlement spot is open yet: [(corner, position with a settlement there, roads needed)] for the empty
        spots within ``reach`` roads of ``seat``'s network."""
        T = D.topology()
        owner, roads = np.asarray(st["node_owner"]), np.asarray(st["edge_owner"])
        dist = np.full(E.NUM_NODES, 99)
        for e, (a, b) in enumerate(T.edge_nodes):
            if roads[e] == seat:
                dist[a] = dist[b] = 0
        for d in range(reach):
            for e, (a, b) in enumerate(T.edge_nodes):
                if roads[e] >= 0:
                    continue
                for x, y in ((a, b), (b, a)):
                    if dist[x] == d and owner[x] in (-1, seat) and dist[y] > d + 1:
                        dist[y] = d + 1
        spots = [n for n in range(E.NUM_NODES) if 1 <= dist[n] <= reach and owner[n] < 0
                 and all(owner[m] < 0 for e in T.node_edges[n] for m in T.edge_nodes[e])]  # fmt: skip
        if int(st[f"p{seat}_settlements_left"]) <= 0:
            return []
        out = []
        for n in spots:
            s = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
            s["node_owner"][n], s["node_level"][n] = seat, 1
            s[f"p{seat}_settlements_left"] -= 1
            s[f"p{seat}_n_settle"] += 1
            s[f"p{seat}_res"] = s[f"p{seat}_res"] - np.array(COSTS["settlement"], np.int32)
            s[f"p{seat}_ratio"] = D.ratios(np.asarray(s["node_port"]), s["node_owner"], seat)
            h = E.Game(seed=0, config=cfg)
            h.set_state(s)
            out.append((n, h, int(dist[n])))
        return out

    @torch.no_grad()
    def _roll_values(self, g: E.Game, roller: int) -> dict:
        """The net's value (roller's view) after each dice total, and the totals' odds; keys are totals as text."""
        codes, probs = g.chance_outcomes(E.A_ROLL)
        vals, obs, rows = {}, [], []
        for c in codes:
            h = g.clone()
            h.apply_outcome(E.A_ROLL, int(c))
            if h.over:
                vals[str(c)] = 1.0 if h.winner == roller else -1.0
            else:
                obs.append(h.obs(h.decision))
                rows.append((str(c), 1.0 if h.decision == roller else -1.0))
        if obs:
            v = self._net(np.stack(obs).astype(np.float32))[1]
            vals.update({c: s * float(x) for (c, s), x in zip(rows, v)})
        return {"roller": roller, "v": vals, "p": {str(c): float(p) for c, p in zip(codes, probs)}}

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
            delta = round(_pct(after) - _pct(base), 1)
            out.append({"text": text, "accept": _pct(after), "decline": _pct(base), "delta": delta, "ok": delta >= 0})
        return out

    def advise_twosheep(self, game) -> dict:
        """Advice for a TwoSheep game tracked by ``twosheep.TwoSheepGame`` (same reply shape as ``advise``)."""
        from .twosheep import Unsupported as TsUnsupported
        from .vinco import describe

        out = {"ok": False, "warnings": [], "notes": []}
        if not game.ready:
            out["error"] = "waiting for a TwoSheep game (open or reload the game page)"
            return out
        if game.winner is not None:
            out.update(ok=True, win=None, my_turn=False, moves=[{"p": 100.0, "text": "Game over"}])
            return out
        try:
            st = game.state()
        except (TsUnsupported, D.BoardError) as e:
            out["error"] = str(e)
            return out
        out["notes"] = list(game.notes)
        g = E.Game(seed=0, config=D.engine_config(game.rules(), game.balanced))
        g.set_state(st)
        dec = int(st["decision"])
        out["my_turn"] = dec == game.human
        p, v, jm = self._scores(g, dec)
        if out["my_turn"] and (wl := win_line(g) or after_roll_line(g)):
            p, v = np.zeros_like(p), 1.0
            p[wl[0]] = 1.0
            out["line"] = [d for d in (describe(st, a) for a in wl) if d["kind"] in LINE_KINDS]
            out["winning"] = True
            out["steps"] = steps(describe(st, a) for a in wl)
        elif self.sims > 0 and st["phase"] != D.P_DISCARD and jm.sum() > 1 and not plain_settle2(st):
            sr = self._search(g, dec, None, self.budget(float(p.max())))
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
            if out.get("winning") and moves:
                moves[0]["wins"] = True
        out["moves"] = moves
        out["legal_mismatch"] = []
        out["ok"] = True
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
        if out["my_turn"] and (wl := win_line(g) or after_roll_line(g)) and all(jm[a] for a in wl[:1]):
            p, v = np.zeros_like(p), 1.0
            p[wl[0]] = 1.0
            out["line"] = [d for d in (describe(st, a) for a in wl) if d["kind"] in LINE_KINDS]
            out["winning"] = True
            out["steps"] = steps(describe(st, a) for a in wl)
        elif self.sims > 0 and st["phase"] != D.P_DISCARD and jm.sum() > 1 and not plain_settle2(st):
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
            if out.get("winning") and moves:
                moves[0]["wins"] = True
        out["moves"] = moves
        out.setdefault("legal_mismatch", [])
        out["ok"] = True
        return out

    @staticmethod
    def _vp_belief(game: ColonistGame, g: E.Game):
        """Odds of how many of the opponent's hidden dev cards are VP cards, from how long each went unplayed."""
        from ..core import belief as B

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

    def _line(self, game: ColonistGame, codec, line) -> list[dict]:
        """The builds on the search's main line (which can pass through a 7, so also discards Colonist can't name)."""
        acts = (int(a) for a in line if not E.A_DISCARD <= a < E.A_DISCARD + 5)
        return [d for d in (self.describe(game, codec.encode(a), a) for a in acts) if d["kind"] in LINE_KINDS]

    def after_values(self, g: E.Game, actions: list[int], sims: int = 0) -> list[int]:
        """Your win chance after each of ``actions`` from ``g`` (your decision): the net's estimate, or a search."""
        me, out = int(g.decision), []
        for a in actions:
            h = g.clone()
            h.apply(int(a))
            if h.over:
                out.append(100 if h.winner == me else 0)
                continue
            dec = int(h.decision)
            v = self._search(h, dec, self._belief, sims)["v"] if sims else self._scores(h, dec)[1]
            out.append(_pct(v if dec == me else -v))
        return out

    def move_text(self, game: ColonistGame, a: int) -> str:
        return self.describe(game, D.ActionCodec(game.bmap).encode(int(a)), int(a))["text"]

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
