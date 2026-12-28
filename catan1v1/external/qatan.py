"""Bridge to QATAN (github.com/vkumud-q/Qatan): mirror a jvstokes-engine game in QATAN's cppanatron
simulator, so QATAN can play in our match harness with the jvstokes engine as referee.

The jvstokes engine stays the referee: it rolls the dice, deals the development cards and makes the
steals, and each outcome is replayed into the mirror. Ports are moved to the slots of cppanatron's
fixed base map (jvstokes's port types, in coastal order), since cppanatron cannot place them elsewhere.
"""

from __future__ import annotations

import math
import os
import sys
from collections import Counter, deque

import numpy as np

from ..core import engine as E

QATAN_DIR = os.environ.get("QATAN_DIR", os.path.join(os.path.dirname(__file__), "..", "..", "..", "qatan"))
if QATAN_DIR not in sys.path:
    sys.path.insert(0, os.path.abspath(QATAN_DIR))

import cppanatron as cpp  # noqa: E402

AT, R, D = cpp.ActionType, cpp.Resource, cpp.DevelopmentCard
RES = (R.BRICK, R.WOOD, R.SHEEP, R.WHEAT, R.ORE)  # in jvstokes's order
RES_J = {r: i for i, r in enumerate(RES)}
CPP_RES = (R.WOOD, R.BRICK, R.SHEEP, R.WHEAT, R.ORE)
DEV = (D.KNIGHT, D.VICTORY_POINT, D.ROAD_BUILDING, D.YEAR_OF_PLENTY, D.MONOPOLY)
RULES = dict(vps_to_win=15, discard_limit=9, friendly_robber=True, balanced_dice=True, official_rules=True)
JV_DESERT = JV_GENERIC = 5
_DIR = cpp.Direction
PORT_SIDE = {_DIR.NORTHEAST: (0, 1), _DIR.EAST: (1, 2), _DIR.SOUTHEAST: (2, 3),
             _DIR.SOUTHWEST: (3, 4), _DIR.WEST: (4, 5), _DIR.NORTHWEST: (5, 0)}  # fmt: skip


def _maps():
    s3 = math.sqrt(3)
    corner = ((0, -1), (s3 / 2, -0.5), (s3 / 2, 0.5), (0, 1), (-s3 / 2, 0.5), (-s3 / 2, -0.5))
    key = lambda x, y: (round(float(x), 2), round(float(y), 2))  # noqa: E731
    t = E.topology()
    jn = {key(*p): i for i, p in enumerate(t["node_xy"])}
    jt = {key(*p): i for i, p in enumerate(t["tile_xy"])}
    n2c, t2c, slots = [-1] * E.NUM_NODES, [None] * E.NUM_TILES, []
    for c, tl in cpp.Game(2, seed=0).board.map.tiles.items():
        cx, cy = s3 * (c[0] + c[2] / 2), 1.5 * c[2]
        if tl.kind == cpp.TileKind.LAND:
            t2c[jt[key(cx, cy)]] = c
        for k, n in enumerate(tl.nodes):
            if n < E.NUM_NODES:
                n2c[jn[key(cx + corner[k][0], cy + corner[k][1])]] = n
        if tl.kind == cpp.TileKind.PORT:
            a, b = PORT_SIDE[tl.port_direction]
            slots.append((math.atan2(cy, cx), c, tl.nodes[a], tl.nodes[b]))
    assert -1 not in n2c and None not in t2c and len(slots) == 9
    edges = [tuple(sorted((n2c[a], n2c[b]))) for a, b in t["edge_nodes"]]
    c2n = {c: j for j, c in enumerate(n2c)}
    slots = [(c, c2n[a], c2n[b]) for _, c, a, b in sorted(slots)]
    return n2c, t2c, edges, c2n, {c: j for j, c in enumerate(t2c)}, {e: j for j, e in enumerate(edges)}, slots


N2C, T2C, EDGES, C2N, C2T, E2J, SLOTS = _maps()


def _port_types(d: dict) -> list[int]:
    t = E.topology()
    port, out, used = d["node_port"], [], set()
    for e in t["coast"]:
        a, b = (int(x) for x in t["edge_nodes"][e])
        if port[a] >= 0 and port[a] == port[b] and not used & {a, b}:
            out.append(int(port[a]))
            used |= {a, b}
    assert len(out) == 9, out
    return out


def layout(d: dict) -> tuple[dict, dict, dict]:
    """jvstokes start state ``d`` with its ports moved to cppanatron's slots, plus that board's
    cppanatron ``land`` and ``ports`` for ``cpp.Game.from_layout``."""
    d = dict(d)
    node_port = np.full(E.NUM_NODES, -1, np.int32)
    ports = {}
    for (c, a, b), p in zip(SLOTS, _port_types(d)):
        node_port[[a, b]] = p
        ports[c] = None if p == JV_GENERIC else RES[p]
    d["node_port"] = node_port
    land = {}
    for t in range(E.NUM_TILES):
        r = int(d["tile_res"][t])
        land[T2C[t]] = (None, None) if r == JV_DESERT else (RES[r], int(d["tile_num"][t]))
    return d, land, ports


def _split(total: int) -> tuple[int, int]:
    a = min(6, total - 1)
    return a, total - a


_KIND_AT = np.array([E.A_SETTLE, E.A_CITY, E.A_ROAD, E.A_ROBBER, E.A_BUYDEV, E.A_TRADE, E.A_KNIGHT, E.A_ROADB,
                     E.A_YOP, E.A_MONO, E.A_ROLL, E.A_END, E.A_DISCARD])  # fmt: skip
_KINDS = ("settle", "city", "road", "robber", "buydev", "trade", "knight", "roadb", "yop", "mono", "roll", "end",
          "discard")  # fmt: skip


def to_jv(action) -> int:
    """jvstokes action index of a cppanatron action."""
    t, v = action.action_type, action.value
    if t == AT.BUILD_SETTLEMENT:
        return E.A_SETTLE + C2N[v]
    if t == AT.BUILD_CITY:
        return E.A_CITY + C2N[v]
    if t == AT.BUILD_ROAD:
        return E.A_ROAD + E2J[tuple(sorted(v))]
    if t == AT.MOVE_ROBBER:
        return E.A_ROBBER + C2T[tuple(v[0])]
    if t == AT.BUY_DEVELOPMENT_CARD:
        return E.A_BUYDEV
    if t == AT.MARITIME_TRADE:
        return E.A_TRADE + E.TRADE_PAIRS.index((RES_J[v[0]], RES_J[v[4]]))
    if t == AT.PLAY_KNIGHT_CARD:
        return E.A_KNIGHT
    if t == AT.PLAY_ROAD_BUILDING:
        return E.A_ROADB
    if t == AT.PLAY_YEAR_OF_PLENTY:
        pair = sorted(RES_J[r] for r in v)
        return E.A_YOP + E.YOP_PAIRS.index((pair[0], pair[-1]))
    if t == AT.PLAY_MONOPOLY:
        return E.A_MONO + RES_J[v]
    if t == AT.ROLL:
        return E.A_ROLL
    if t == AT.END_TURN:
        return E.A_END
    if t == AT.DISCARD_RESOURCE:
        return E.A_DISCARD + RES_J[v]
    raise ValueError(f"no jvstokes action for {action}")


class Mirror:
    """cppanatron copy of one jvstokes game, kept in step by replaying each move and chance outcome."""

    def __init__(self, land: dict, ports: dict, seed: int = 0):
        self.g = cpp.Game.from_layout(2, land, ports, seed=seed, **RULES)
        self.pending: list = []  # discards jvstokes took before cppanatron asks for them
        self.stats: Counter = Counter()
        self.recent: deque = deque(maxlen=4)
        self.split = False

    def _find(self, typ, pred=lambda v: True, color=None):
        for x in self.g.playable_actions:
            if x.action_type == typ and (color is None or x.color == color) and pred(x.value):
                return x
        return None

    def apply(self, a: int, p: int, pre: dict | None, post: dict) -> None:
        """Replay jvstokes action ``a`` by seat ``p``; ``pre``/``post`` are the jvstokes states around it
        (``pre`` is needed only for robber moves and card purchases)."""
        g, kw, act = self.g, {}, None
        self.recent.append(f"s{p}:{E.action_name(a)}@{g.current_player_index}:{str(g.current_prompt)[13:]}")
        if a < E.A_CITY:
            act = self._find(AT.BUILD_SETTLEMENT, lambda v: v == N2C[a])
        elif a < E.A_ROAD:
            act = self._find(AT.BUILD_CITY, lambda v: v == N2C[a - E.A_CITY])
        elif a < E.A_ROBBER:
            act = self._find(AT.BUILD_ROAD, lambda v: tuple(sorted(v)) == EDGES[a - E.A_ROAD])
        elif a < E.A_BUYDEV:
            c = T2C[a - E.A_ROBBER]
            lost = pre[f"p{1 - p}_res"] - post[f"p{1 - p}_res"]
            moves = [x for x in g.playable_actions if x.action_type == AT.MOVE_ROBBER and tuple(x.value[0]) == c]
            steal = [x for x in moves if x.value[1] is not None]
            if lost.sum() == 1 and steal:
                act, kw = steal[0], dict(stolen_resource=RES[int(np.argmax(lost))])
            else:
                act = next((x for x in moves if x.value[1] is None), moves[0] if moves else None)
        elif a == E.A_BUYDEV:
            new = (post[f"p{p}_dev"] + post[f"p{p}_dev_new"]) - (pre[f"p{p}_dev"] + pre[f"p{p}_dev_new"])
            act, kw = self._find(AT.BUY_DEVELOPMENT_CARD), dict(development_card=DEV[int(np.argmax(new))])
        elif a < E.A_KNIGHT:
            gv, tk = E.TRADE_PAIRS[a - E.A_TRADE]
            act = self._find(AT.MARITIME_TRADE, lambda v: v[0] == RES[gv] and v[4] == RES[tk])
        elif a == E.A_KNIGHT:
            act = self._find(AT.PLAY_KNIGHT_CARD)
        elif a == E.A_ROADB:
            act = self._find(AT.PLAY_ROAD_BUILDING)
        elif a < E.A_MONO:
            pair = list(E.YOP_PAIRS[a - E.A_YOP])
            act = self._find(AT.PLAY_YEAR_OF_PLENTY, lambda v: sorted(RES_J[r] for r in v) == pair)
        elif a < E.A_ROLL:
            act = self._find(AT.PLAY_MONOPOLY, lambda v: v == RES[a - E.A_MONO])
        elif a == E.A_ROLL:
            act, kw = self._find(AT.ROLL), dict(dice=_split(int(post["last_roll"])))
        elif a == E.A_END:
            act = self._find(AT.END_TURN)
        else:
            r = RES[a - E.A_DISCARD]
            act = self._find(AT.DISCARD_RESOURCE, lambda v: v == r, g.colors[p])
            if act is None or self.pending:
                self.pending.append((g.colors[p], r))
                self._flush()
                self.sync(post)
                return
        if act is None:
            self.stats["missing"] += 1
            why = "over" if g.winning_player_index is not None else E.action_name(a).split("(")[0]
            self.stats["missing:" + why] += 1
            return
        g.execute(act, **kw)
        self._flush()
        self.sync(post)

    def _flush(self) -> None:
        k = 0
        while k < len(self.pending):
            col, r = self.pending[k]
            act = self._find(AT.DISCARD_RESOURCE, lambda v, r=r: v == r, col)
            if act is None:
                k += 1
                continue
            self.g.execute(act)
            self.pending.pop(k)
            k = 0

    def sync(self, d: dict) -> None:
        """Count, then overwrite, any hand or bank that differs from jvstokes's."""
        g = self.g
        if self.pending:
            if int(d["phase"]) == 4:
                return
            # jvstokes finished the discards but some never matched cppanatron's: finish them there, then
            # overwrite the hands below, so the mirror can't stay out of step for the rest of the game
            self.stats["pending_stuck"] += 1
            while g.is_discarding:
                g.execute(next(iter(g.playable_actions)))
            self.pending.clear()
        if g.is_discarding and int(d["phase"]) != 4:
            # cppanatron still wants a discard jvstokes doesn't: finish it there (the hands are overwritten below)
            cards = [int(np.sum(d[f"p{q}_res"])) for q in range(2)]
            self.stats[f"extra_discard:jv{cards}:cpp{[int(sum(g.player(q).resources)) for q in range(2)]}"] += 1
            while g.is_discarding:
                g.execute(next(iter(g.playable_actions)))
        if not self.split:
            self._compare_buildings(d)
        for q in range(2):
            hand = [int(d[f"p{q}_res"][RES_J[r]]) for r in CPP_RES]
            if list(g.player(q).resources) != hand:
                self.stats["hand_fix"] += 1
                g.set_resources(q, hand)
        bank = [int(d["bank"][RES_J[r]]) for r in CPP_RES]
        if list(g.resource_bank) != bank:
            self.stats["bank_fix"] += 1
            g.set_resource_bank(bank)
        if g.winning_player_index is None and g.current_player_index != int(d["decision"]) and int(d["phase"]) != 4:
            # (both seats discarding in a different order is expected: ``view`` lines that up)
            self.stats["turn_desync"] += 1
            self.stats[f"turn_desync:{int(d['phase'])}:{g.current_prompt}"] += 1

    def _compare_buildings(self, d: dict) -> None:
        g, mine = self.g, {}
        for cn, (col, b) in g.board.buildings.items():
            mine[C2N[cn]] = (g.colors.index(col), 1 if b == cpp.Building.SETTLEMENT else 2)
        diff = []
        for n in range(len(N2C)):
            theirs = (int(d["node_owner"][n]), int(d["node_level"][n]))
            if mine.get(n, (-1, 0)) != theirs:
                diff.append(f"n{n}=jv{theirs}/cpp{mine.get(n, (-1, 0))}")
        if diff:
            self.split = True
            self.stats["board_split"] += 1
            self.stats[f"split:{' '.join(diff)} after {' | '.join(self.recent)}"] += 1

    def view(self, p: int):
        """The game as seat ``p`` should see it when jvstokes asks ``p`` to move: when both discard,
        jvstokes and cppanatron disagree on who goes first, so the other seat's discards are filled in."""
        g = self.g
        if g.current_player_index == p and not self.pending:
            return g
        g = g.copy()
        while g.is_discarding and g.current_player_index != p:
            g.execute(next(iter(g.playable_actions)))
        for col, r in self.pending:
            act = next((x for x in g.playable_actions if x.action_type == AT.DISCARD_RESOURCE and x.color == col
                        and x.value == r), None)  # fmt: skip
            if act is not None:
                g.execute(act)
        return g


def _unpin(obj, depth: int = 3) -> int:
    """Stop QATAN's search buffers using pinned memory; returns how many were changed.

    Pinned blocks freed when a buffer grows stay in torch's host cache: in a 64-game teacher run this
    reached 9 GB within minutes and was still growing.
    """
    import torch
    from qatan.fast_search import _Buffers

    n = 0
    for v in vars(obj).values():
        if isinstance(v, _Buffers):
            assert v.cap == 0
            v.pin, n = False, n + 1
        elif depth and hasattr(v, "__dict__") and not isinstance(v, torch.nn.Module):
            n += _unpin(v, depth - 1)
    return n


# parts of QATAN's search after setup that ``cut=`` switches off (join several with "+")
CUTS = {
    "playouts": "samples=0",  # no play-outs: the planned-turn values decide
    "plan2": "ply2_plans=0",  # no look at our own next turn after the reply
    "reply": "reply_plans=0,ply2_plans=0,reply_leaf_k=1",  # no opponent reply either: this turn's plan only
}


class QatanSide:
    """A match-harness player (``f(env, obs, mask, idx) -> actions``) that asks QATAN for each move.

    ``mirrors`` must hold one ``Mirror`` per environment; the match updates them after every step.
    ``chunk``: most games searched in one batch. QATAN's buffers keep the size of the largest batch, which
    with 64 games at once reached 13 GB.
    ``opening`` / ``search``: False switches off the preset's opening search / its search after setup.
    ``cut``: parts of the search after setup to switch off, see ``CUTS``.
    ``last_ok``: for the last call's moves, whether QATAN chose it (False for desynced games' stand-in moves).
    """

    def __init__(
        self,
        preset: str = "v53_fast",
        device: str = "auto",
        seed: int = 0,
        chunk: int = 16,
        opening: bool = True,
        search: bool = True,
        cut: str = "",
    ):
        from qatan import load_qatan_bot
        from qatan.player import ROAD, SETTLEMENT

        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bot = load_qatan_bot(preset=preset, device=device)
        if not opening:
            self.bot.opener = None  # setup moves come from QATAN's placement net alone
        if not search:
            self.bot.searcher = None  # moves after setup come from QATAN's net alone
        elif cut:
            from qatan import PRESETS
            from qatan.deep_search import DeepConfig, DeepSearcher

            text = next(p["search"] for p in PRESETS if p["id"] == preset)
            cfg = DeepConfig.parse(",".join([text] + [CUTS[c] for c in cut.split("+")]))
            cfg.guess = False
            b = self.bot
            b.searcher = DeepSearcher(b.actor, b.critic, b.spaces, cfg, device=device, seed=seed)
        self.unpinned = _unpin(self.bot)
        self.bot.seed = seed
        self.phases = SETTLEMENT, ROAD
        self.mirrors: list[Mirror] = []
        self.stats: Counter = Counter()
        self.player = None
        self.last_ok = np.zeros(0, bool)
        self.chunk = chunk
        self.capped: set = set()  # games past QATAN's 400-turn limit, which it scores as draws

    def __call__(self, env, obs, mask, idx):
        bot, (SETTLE, ROAD) = self.bot, self.phases
        games, fasts, picks, direct = {}, {}, {}, {}
        groups: dict[str, list] = {"open": [], "net": [], "search": []}
        for i in idx:
            mi, p = self.mirrors[i], int(self.player[i])
            discard = mask[i, E.A_DISCARD : E.A_DISCARD + 5].any()
            g = mi.view(p) if discard and mi.g.is_discarding else None
            if discard and (g is None or not g.is_discarding or g.current_player_index != p):
                # jvstokes wants a discard QATAN's copy doesn't (it would pick builds): discard the card held most,
                # keeping the hand even. When both seats discard in a different order, ``view`` lines it up.
                held = np.full(5, -1)
                for r, c in zip(CPP_RES, mi.g.player(p).resources):
                    held[RES_J[r]] = c - sum(1 for col, x in mi.pending if col == mi.g.colors[p] and x == r)
                held[~mask[i, E.A_DISCARD : E.A_DISCARD + 5].astype(bool)] = -99
                direct[i] = E.A_DISCARD + int(np.argmax(held))
                self.stats["discard_direct"] += 1
                continue
            if mi.g.is_discarding and not mask[i, E.A_DISCARD : E.A_DISCARD + 5].any():
                # jvstokes has finished the discards but cppanatron hasn't: catch it up before QATAN looks
                self.stats["discard_catchup"] += 1
                mi.sync(env.get_state(int(i)))
            if g is None:
                g = mi.view(p)
            if g.current_player_index != int(self.player[i]) or g.winning_player_index is not None:
                self.stats["desync"] += 1
                continue
            bot.seed += 1
            games[i], fasts[i] = g, cpp.FastGame(g, bot.seed)
            f = fasts[i]
            if f.over:
                # QATAN's engine calls the game a draw after 400 turns and has no moves from then on: pass
                self.capped.add(int(i))
                del games[i], fasts[i]
                direct[i] = E.A_END if mask[i, E.A_END] else int(np.flatnonzero(mask[i])[0])
                continue
            legal = [int(a) for a in f.legal_flat()]
            if len(legal) == 1:
                picks[i] = legal[0]
            elif bot.opener is not None and (f.phase == SETTLE or (f.phase == ROAD and bot.open_roads > 1)):
                groups["open"].append(i)
            elif f.phase in (SETTLE, ROAD) or bot.searcher is None:
                groups["net"].append(i)
            else:
                groups["search"].append(i)
        placer = bot.opening_net if bot.opening_net is not None else bot.actor
        for c in range(0, len(groups["open"]), self.chunk):
            part = groups["open"][c : c + self.chunk]
            out = bot.opener.search([fasts[i] for i in part], placer, bot.critic)[0]
            picks.update(zip(part, (int(x) for x in out)))
        for i in groups["net"]:
            picks[i] = bot._network(fasts[i], placer if fasts[i].phase in (SETTLE, ROAD) else bot.actor)[0]
        for c in range(0, len(groups["search"]), self.chunk):
            part = groups["search"][c : c + self.chunk]
            out = bot.searcher.choose_fast([fasts[i] for i in part])
            picks.update(zip(part, (int(x) for x in out)))
        acts, self.last_ok = np.zeros(len(idx), np.int32), np.zeros(len(idx), bool)
        for k, i in enumerate(idx):
            if i in direct:
                acts[k], self.last_ok[k] = direct[i], False
                self.stats["moves"] += 1
                continue
            a = -1
            if i in picks:
                try:
                    a = to_jv(bot.spaces.space.decode(picks[i], games[i]))
                except (ValueError, KeyError):
                    a = -1
            if a < 0 or not mask[i, a]:
                self.stats["illegal" if a >= 0 else "fallback"] += 1
                if a >= 0:
                    kind = _KINDS[int(np.searchsorted(_KIND_AT, a, side="right")) - 1]
                    self.stats[f"illegal:{kind}:{games[i].current_prompt}"] += 1
                    if kind == "trade" and self.stats["trade_dumps"] < 4:
                        self.stats["trade_dumps"] += 1
                        legal = [E.TRADE_PAIRS[t] for t in np.flatnonzero(mask[i, E.A_TRADE : E.A_KNIGHT])]
                        act = bot.spaces.space.decode(picks[i], games[i])
                        self.stats[f"tradedump:{act.value} jv{E.TRADE_PAIRS[a - E.A_TRADE]} legal{legal}"] += 1
                ok = mask[i].copy()
                ok[E.A_TRADE : E.A_KNIGHT] = 0  # no more bank trades, or QATAN can loop on trades until the action cap
                if not ok.any():
                    ok = mask[i]
                a = self._network_pick(fasts[i], games[i], ok) if i in fasts else -1
                if a < 0:
                    a = E.A_END if mask[i, E.A_END] else int(np.flatnonzero(mask[i])[0])
            self.last_ok[k] = i in fasts and mask[i, a]
            acts[k] = a
            self.stats["moves"] += 1
        return acts

    def values(self, idx) -> np.ndarray:
        """QATAN's win estimate in [-1, 1] for the player to move in each listed game (nan where the mirror is out
        of step): its critic's value, used as a value target alongside the result."""
        import torch

        bot, out, rows = self.bot, np.full(len(idx), np.nan, np.float32), []
        for j, i in enumerate(idx):
            g = self.mirrors[i].view(int(self.player[i]))
            if g.current_player_index == int(self.player[i]) and g.winning_player_index is None:
                rows.append((j, cpp.FastGame(g, 0)))
        b = bot.buf
        val_fn = getattr(bot.critic, "value_only", None)
        keys = ("tiles", "nodes", "edges", "players", "glob")
        for c in range(0, len(rows), self.chunk):
            part = rows[c : c + self.chunk]
            b.ensure(len(part))
            for k, (_, f) in enumerate(part):
                f.encode(f.current_player_index, b.tiles[k], b.nodes[k], b.edges[k], b.players[k], b.glob[k],
                         b.mask[k], bot.version)  # fmt: skip
            x = {key: torch.as_tensor(getattr(b, key)[: len(part)], device=bot.device) for key in keys}
            with torch.no_grad():
                if val_fn is not None:
                    v = val_fn(**x).float()
                else:
                    m = torch.as_tensor(b.mask[: len(part)], device=bot.device).bool()
                    v = torch.tanh(0.5 * bot.critic(**x, mask=m)[2].float())
            out[[j for j, _ in part]] = v.cpu().numpy()
        return out

    def _network_pick(self, fast, game, ok) -> int:
        """QATAN's network's best move among those jvstokes allows (it forbids giving a resource
        received from the bank this turn), or -1."""
        import torch

        bot = self.bot
        b = bot.buf
        b.ensure(1)
        fast.encode(fast.current_player_index, b.tiles[0], b.nodes[0], b.edges[0], b.players[0], b.glob[0],
                    b.mask[0], bot.version)  # fmt: skip
        keys = ("tiles", "nodes", "edges", "players", "glob")
        x = {k: torch.as_tensor(getattr(b, k)[:1], device=bot.device) for k in keys}
        with torch.no_grad():
            out = bot.actor(**x, mask=torch.as_tensor(b.mask[:1], device=bot.device).bool())
        logits = out[0][0].float().cpu().numpy()
        legal = {int(f) for f in fast.legal_flat()}
        for f in np.argsort(-logits):
            if int(f) in legal:
                a = to_jv(bot.spaces.space.decode(int(f), game))
                if ok[a]:
                    return a
        return -1

    def observe(self, player, acts, live):
        pass
