"""Plain-language reasons for any decision, without a language model.

Play the advisor's move and the move it is compared with (yours, or its next-best option) on copies of the engine
game, measure what changed for both players (production, resources, what each can build and how soon, discard risk,
the road and army races, the spots left to settle, the opponent's cards), and name the largest differences in the
advisor's favour, plus the biggest thing it gives up. Each rule below is one kind of reason; add rules to cover more.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core import engine as E
from .vinco import RES, _tiles, describe

PIP = {n: 6 - abs(7 - n) for n in range(2, 13)}
COST = {"settlement": (1, 1, 1, 1, 0), "city": (0, 0, 0, 2, 3), "dev card": (0, 0, 1, 1, 1), "road": (1, 1, 0, 0, 0)}
WORTH = {"settlement": 3.0, "city": 3.0, "dev card": 1.5, "road": 0.8}  # how much a turn sooner matters, by build
NEVER = 20  # turns: "out of reach" for a build's ETA
KEEP = 7  # a 7 costs half the hand above this many cards
REASONS_FROM = 3  # win-chance points: cheaper moves are within the search's noise and get no reasons


def _topo():
    t = E.topology()
    nb = [[] for _ in range(54)]
    for e, (x, y) in enumerate(t["edge_nodes"]):
        nb[int(x)].append((int(y), e))
        nb[int(y)].append((int(x), e))
    return t["tile_nodes"], t["edge_nodes"], nb


TILE_NODES, EDGE_NODES, NEIGH = _topo()
NODE_TILES = [[t for t in range(19) if n in TILE_NODES[t]] for n in range(54)]


def spot_dots(st: dict, n: int) -> int:
    return sum(PIP.get(int(st["tile_num"][t]), 0) for t in NODE_TILES[n])


def open_spots(st: dict) -> list[int]:
    own = st["node_owner"]
    return [n for n in range(54) if own[n] < 0 and all(own[m] < 0 for m, _ in NEIGH[n])]


def road_dist(st: dict, p: int, limit: int = 3) -> dict[int, int]:
    """Roads needed from player ``p``'s network to each corner (0: on it), through corners and edges not theirs."""
    own, road = st["node_owner"], st["edge_owner"]
    start = {n for n in range(54) if own[n] == p} | {int(x) for e in np.flatnonzero(road == p) for x in EDGE_NODES[e]}
    dist, frontier = {n: 0 for n in start}, list(start)
    for d in range(1, limit + 1):
        nxt = []
        for n in frontier:
            if own[n] >= 0 and own[n] != p:
                continue
            for m, e in NEIGH[n]:
                if m not in dist and road[e] < 0:
                    dist[m] = d
                    nxt.append(m)
        frontier = nxt
    return dist


@dataclass
class Facts:
    vp: int
    dots: np.ndarray  # production per resource, dots out of 36 per roll (robber's tile left out)
    hand: np.ndarray
    ratio: np.ndarray
    road: int
    knights: int
    lr: bool
    la: bool
    devs: int
    eta: dict  # build -> turns until you can pay for it (0: now, bank trades included)
    reach: tuple  # (dots, corner) of the best open spot within one road, or (0, -1)
    near: tuple  # the same within two roads
    blocked: int  # dots of yours under the robber


def _afford(hand, ratio, cost) -> bool:
    need = sum(max(0, c - h) for h, c in zip(hand, cost, strict=True))
    spare = sum(max(0, h - c) // r for h, c, r in zip(hand, cost, ratio, strict=True))
    return spare >= need


def _eta(hand, ratio, dots, cost) -> int:
    if _afford(hand, ratio, cost):
        return 0
    worst = 0.0
    for h, c, d in zip(hand, cost, dots, strict=True):
        if c > h:
            worst = max(worst, NEVER if d == 0 else (c - h) * 18 / d)  # two rolls a round, d/36 each
    return int(min(NEVER, max(1, round(worst))))


def facts(st: dict, p: int, setup: bool = False) -> Facts:
    dots, blocked = np.zeros(5, int), 0
    for t in range(19):
        num, res = int(st["tile_num"][t]), int(st["tile_res"][t])
        if not num or not 0 <= res < 5:
            continue
        mine = sum(int(st["node_level"][n]) for n in TILE_NODES[t] if st["node_owner"][n] == p)
        if t == int(st["robber"]):
            blocked += PIP[num] * mine
        else:
            dots[res] += PIP[num] * mine
    hand, ratio = st[f"p{p}_res"].astype(int), st[f"p{p}_ratio"].astype(int)
    left = {"settlement": st[f"p{p}_settlements_left"], "city": st[f"p{p}_cities_left"], "dev card": st["deck_n"],
            "road": st[f"p{p}_roads_left"]}  # fmt: skip
    eta = {b: (_eta(hand, ratio, dots, c) if left[b] > 0 else NEVER) for b, c in COST.items()}
    free = open_spots(st)
    if setup:
        reach = near = max(((spot_dots(st, n), n) for n in free), default=(0, -1))
    else:
        dist = road_dist(st, p, 2)
        reach = max(((spot_dots(st, n), n) for n in free if dist.get(n, 9) <= 1), default=(0, -1))
        near = max(((spot_dots(st, n), n) for n in free if dist.get(n, 9) <= 2), default=(0, -1))
        if reach[1] < 0 or not left["settlement"]:
            eta["settlement"] = NEVER
    return Facts(
        vp=0, dots=dots, hand=hand, ratio=ratio, road=int(st[f"p{p}_road_len"]), knights=int(st[f"p{p}_played"][0]),
        lr=int(st["lr_holder"]) == p, la=int(st["la_holder"]) == p, devs=int(st[f"p{p}_dev"].sum()), eta=eta,
        reach=reach, near=near, blocked=blocked,
    )  # fmt: skip


@dataclass
class Side:
    """One side of the comparison: the state after a move, with both players' facts."""

    st: dict
    me: Facts
    them: Facts
    over: bool = False
    won: bool = False


def _side(g: E.Game, a: int | None, me: int, setup: bool) -> Side:
    h = g.clone()
    if a is not None:
        h.apply(int(a))
    st = h.state()
    s = Side(st, facts(st, me, setup), facts(st, 1 - me, setup), bool(h.over), bool(h.over) and h.winner == me)
    s.me.vp, s.them.vp = h.total_vp(me), h.public_vp(1 - me)
    return s


@dataclass
class Ctx:
    g0: dict  # the state before the move
    me: int
    best: int
    alt: int | None  # None: compared with the position before the move
    kind: str
    alt_kind: str | None
    a: Side  # after the advisor's move
    b: Side  # after the other move, or before
    setup: bool

    @property
    def lucky(self) -> bool:
        """A roll's cards or a robber's steal are luck: rules about the hand after the move skip these."""
        return bool({self.kind, self.alt_kind} & {"roll", "robber"})


Reason = tuple[float, str, str]  # (weight, tag, text); a negative weight is something the advisor's move gives up
RULES: list[Callable[[Ctx], list[Reason]]] = []


def rule(f):
    RULES.append(f)
    return f


def _res_list(v) -> str:
    return ", ".join(f"{int(x)} {RES[r]}" for r, x in enumerate(v) if x)


def _turns(n: int) -> str:
    return "now" if n == 0 else "out of reach" if n >= NEVER else f"in about {n} turn{'s' * (n != 1)}"


@rule
def win(c: Ctx) -> list[Reason]:
    if c.a.won and not c.b.won:
        return [(100, "win", "It wins the game on the spot.")]
    out = []
    if c.a.me.vp > c.b.me.vp:
        d = c.a.me.vp - c.b.me.vp
        out.append((6 * d, "vp", f"It's worth {d} VP more, {c.a.me.vp} of {15}."))
    return out


@rule
def production(c: Ctx) -> list[Reason]:
    a, b, out = c.a.me, c.b.me, []
    d = int(a.dots.sum() - b.dots.sum())
    gain = [RES[r] for r in range(5) if a.dots[r] > b.dots[r]]
    if d >= 2 and c.kind == "city":
        n = c.best - E.A_CITY
        out.append((1.2 * d, "production", f"A city doubles {_tiles(c.g0, n)}: {d} more dots of {', '.join(gain)}."))
    elif d >= 2:
        out.append((1.2 * d, "production", f"{d} more dots of production ({', '.join(gain)})."))
    elif d <= -3:
        out.append((1.2 * d, "production", f"It gives up {-d} dots of production for that."))
    new = [RES[r] for r in range(5) if a.dots[r] and not b.dots[r]]
    if new:
        scarce = [r for r in new if _board_dots(c.g0, RES.index(r)) <= 10]
        txt = f"Your first {' and '.join(new)} income"
        txt += (
            f": {' and '.join(scarce)} {'is' if len(scarce) == 1 else 'are'} scarce on this board." if scarce else "."
        )
        out.append((3.5 * len(new) + 2 * len(scarce), "new resource", txt))
    if b.blocked > a.blocked and c.kind in ("robber", "knight"):
        out.append(
            (
                1.2 * (b.blocked - a.blocked),
                "unblock",
                f"It frees {b.blocked - a.blocked} dots of yours from the robber.",
            )
        )
    return out


def _board_dots(st: dict, r: int) -> int:
    return sum(PIP.get(int(st["tile_num"][t]), 0) for t in range(19) if int(st["tile_res"][t]) == r)


@rule
def opponent_production(c: Ctx) -> list[Reason]:
    d = int(c.b.them.dots.sum() - c.a.them.dots.sum())
    if d < 2 or c.kind == c.alt_kind == "robber":
        return []
    what = [RES[r] for r in range(5) if c.b.them.dots[r] > c.a.them.dots[r]]
    how = "The robber there" if c.kind in ("robber", "knight") else "It"
    return [(1.1 * d, "block", f"{how} costs them {d} dots of {', '.join(what)}.")]


@rule
def builds(c: Ctx) -> list[Reason]:
    out = []
    if c.lucky or c.setup:
        return out
    built = {"road": "road", "settle": "settlement", "city": "city", "buy_dev": "dev card"}.get(c.alt_kind or "")
    for b, w in WORTH.items():
        if b == built:  # "keep the cards for a road" is no reason not to build that road
            continue
        ea, eb = c.a.me.eta[b], c.b.me.eta[b]
        if ea < eb and (eb - ea >= 2 or ea == 0):
            out.append(
                (
                    w * min(6, eb - ea),
                    "build",
                    (
                        f"Keeping the cards leaves you a {b} {_turns(ea)}, instead of {_turns(eb)} after spending them."
                        if c.kind == "end_turn"
                        else f"You can pay for a {b} {_turns(ea)}, instead of {_turns(eb)}."
                    ),
                )
            )
    return out


@rule
def threats(c: Ctx) -> list[Reason]:
    out = []
    for b, w in (("settlement", 2.0), ("city", 2.0)):
        ea, eb = c.a.them.eta[b], c.b.them.eta[b]
        if ea > eb and ea - eb >= 2:
            later = "much later" if ea >= NEVER else _turns(ea)
            out.append((w * min(5, ea - eb), "slow them", f"Their next {b}: {later} instead of {_turns(eb)}."))
    return out


@rule
def discard(c: Ctx) -> list[Reason]:
    ha, hb = int(c.a.me.hand.sum()), int(c.b.me.hand.sum())
    if c.setup or c.kind == "discard" or c.lucky:
        return []
    if hb > KEEP >= ha:
        return [(0.6 * (hb // 2), "7s", f"It gets you down to {ha} cards, so a 7 can't take {hb // 2} of them.")]
    return []


@rule
def races(c: Ctx) -> list[Reason]:
    a, b, out = c.a, c.b, []
    if a.me.lr and not b.me.lr:
        out.append((12, "longest road", "It takes Longest Road: 2 VP."))
    elif a.me.road > b.me.road and a.me.road >= max(4, a.them.road - 1) and not a.me.lr:
        out.append(
            (
                2,
                "longest road",
                f"Your road gets to {a.me.road}, against their {a.them.road}: Longest Road needs 5 and the lead.",
            )
        )
    if a.me.la and not b.me.la:
        out.append((12, "largest army", "It takes Largest Army: 2 VP."))
    elif a.me.knights > b.me.knights and not a.me.la:
        out.append(
            (
                2,
                "largest army",
                f"Knight {a.me.knights} for Largest Army (they have {a.them.knights}; it needs 3 and the lead).",
            )
        )
    return out


@rule
def spots(c: Ctx) -> list[Reason]:
    """Settling and roads: the spot itself, the best spot it leaves you, and the best spot it leaves them."""
    out = []
    if c.kind in ("settle", "city"):
        n = (c.best - E.A_SETTLE) if c.kind == "settle" else (c.best - E.A_CITY)
        port = int(c.g0["node_port"][n])
        if (
            c.kind == "settle"
            and port >= 0
            and (c.alt_kind != "settle" or int(c.g0["node_port"][c.alt - E.A_SETTLE]) != port)
        ):
            what = "a 3:1 port" if port == 5 else f"a 2:1 {RES[port]} port"
            strong = port < 5 and c.a.me.dots[port] >= 5
            out.append(
                (
                    4 if strong else 1.5,
                    "port",
                    f"It comes with {what}"
                    + (f", and you make {c.a.me.dots[port]} dots of {RES[port]}." if strong else "."),
                )
            )
    their_b, their_a = (
        c.b.them.near if not c.setup else c.b.them.reach,
        c.a.them.near if not c.setup else c.a.them.reach,
    )
    if their_b[0] - their_a[0] >= 2 and their_b[1] >= 0:
        out.append(
            (
                1.3 * (their_b[0] - their_a[0]),
                "deny",
                f"It takes away their best spot, {_tiles(c.g0, their_b[1])} ({their_b[0]} dots).",
            )
        )
    if c.kind == "road" and not c.setup:
        ra, rb = c.a.me.reach, c.b.me.reach
        if ra[0] > rb[0] and ra[1] >= 0:
            out.append(
                (
                    1.0 * (ra[0] - rb[0]) + 1,
                    "expand",
                    f"It puts you one road from {_tiles(c.a.st, ra[1])} ({ra[0]} dots).",
                )
            )
        elif c.a.me.near[0] > c.b.me.near[0] and c.a.me.near[1] >= 0:
            na = c.a.me.near
            txt = f"It heads for {_tiles(c.a.st, na[1])} ({na[0]} dots), two roads away."
            out.append((0.6 * (na[0] - c.b.me.near[0]) + 1, "expand", txt))
    if c.setup and c.kind == "road":
        tgt = _road_target(c.a.st, c.best - E.A_ROAD, c.me)
        if tgt is not None:
            out.append((3, "expand", f"It heads for {_tiles(c.a.st, tgt)} ({spot_dots(c.a.st, tgt)} dots)."))
    return out


def _road_target(st: dict, e: int, me: int) -> int | None:
    """The best open spot a setup road points at: one more road from its far end."""
    x, y = (int(v) for v in EDGE_NODES[e])
    far = y if st["node_owner"][x] == me else x
    free = set(open_spots(st))
    cand = [m for m, _ in NEIGH[far] if m in free] + ([far] if far in free else [])
    return max(cand, key=lambda n: spot_dots(st, n), default=None)


@rule
def mix(c: Ctx) -> list[Reason]:
    """Two spots of the same kind: the resource the advisor's adds that you are short of."""
    if c.kind not in ("settle", "city") or c.alt_kind not in ("settle", "city"):
        return []
    a, b, out = c.a.me.dots, c.b.me.dots, []
    need = (3, 4) if c.kind == "city" or not c.setup else range(5)
    short = [r for r in need if a[r] > b[r] and b[r] <= 4]
    if short:
        r = max(short, key=lambda r: a[r] - b[r])
        why = "cities need it" if r in (3, 4) and c.kind == "city" else "you're short of it"
        txt = f"It adds {a[r] - b[r]} dots of {RES[r]}, and {why} ({b[r]} dots otherwise)."
        out.append((2 + 0.6 * (a[r] - b[r]), "mix", txt))
    if c.setup and c.kind == "settle":
        n, m = c.best - E.A_SETTLE, c.alt - E.A_SETTLE
        da, db = spot_dots(c.g0, n), spot_dots(c.g0, m)
        if da > db:
            out.append((1.0 * (da - db) + 1, "spot", f"{_tiles(c.g0, n)} is {da} dots, against {db} for yours."))
        na, nb = _nums(c.g0, n), _nums(c.g0, m)
        if len(set(na)) == len(na) and len(set(nb)) < len(nb):
            out.append((1.5, "numbers", "Its numbers are all different, so your income doesn't hang on one roll."))
    return out


def _nums(st: dict, n: int) -> list[int]:
    return [int(st["tile_num"][t]) for t in NODE_TILES[n] if st["tile_num"][t]]


def _numbers(st: dict, p: int) -> set[int]:
    return {
        int(st["tile_num"][t])
        for t in range(19)
        if st["tile_num"][t]
        for n in TILE_NODES[t]
        if st["node_owner"][n] == p
    }


@rule
def close_call(c: Ctx) -> list[Reason]:
    """Two moves of the same kind that the big rules can't tell apart: the small differences that remain."""
    out: list[Reason] = []
    if c.kind != c.alt_kind or c.kind not in ("settle", "city", "road"):
        return out
    a, b = c.a.me, c.b.me
    d = int(a.dots.sum() - b.dots.sum())
    if c.kind in ("settle", "city") and d == 1:
        out.append((1.0, "production", "One more dot of production than yours."))
    if c.kind in ("settle", "city"):
        na, nb = _numbers(c.a.st, c.me), _numbers(c.b.st, c.me)
        if len(na) > len(nb):
            new = sorted(na - nb)
            out.append((0.9 + 0.3 * (len(na) - len(nb)), "numbers",
                        f"It adds {'/'.join(map(str, new))} to your numbers, so more rolls pay you."))  # fmt: skip
        if c.kind == "city":
            ca, cb = int(a.dots[3] + a.dots[4]), int(b.dots[3] + b.dots[4])
            if ca > cb:
                out.append((1.0 + 0.4 * (ca - cb), "city res",
                            f"You'd make {ca} dots of grain and ore, what cities need, against {cb}."))  # fmt: skip
            lo = int(np.argmin(np.where(b.dots > 0, b.dots, 99)))
            if a.dots[lo] > b.dots[lo] and not ca > cb:
                out.append((1.0, "weakest", f"It doubles your {RES[lo]}, your weakest resource ({b.dots[lo]} dots)."))
        ta, tb = int((a.dots > 0).sum()), int((b.dots > 0).sum())
        if ta > tb:
            out.append((1.2 * (ta - tb), "spread", f"You'd produce {ta} of the 5 resources, against {tb}."))
        if not c.setup and c.kind == "settle":
            ra, rb = a.reach, b.reach
            if ra[0] > rb[0] and ra[1] >= 0:
                out.append((0.5 * (ra[0] - rb[0]) + 0.5, "expand",
                            f"It keeps {_tiles(c.a.st, ra[1])} ({ra[0]} dots) one road away for later."))  # fmt: skip
    if c.kind == "road" and not c.setup:
        oa = len([n for n, k in road_dist(c.a.st, c.me, 2).items() if k <= 2 and n in set(open_spots(c.a.st))])
        ob = len([n for n, k in road_dist(c.b.st, c.me, 2).items() if k <= 2 and n in set(open_spots(c.b.st))])
        if oa > ob:
            out.append((0.6 * (oa - ob) + 0.4, "options", f"It opens {oa} spots within two roads, against {ob}."))
        pa = [n for n, k in road_dist(c.a.st, c.me, 1).items() if k <= 1 and c.a.st["node_port"][n] >= 0
              and n in set(open_spots(c.a.st))]  # fmt: skip
        pb = [n for n, k in road_dist(c.b.st, c.me, 1).items() if k <= 1 and c.b.st["node_port"][n] >= 0
              and n in set(open_spots(c.b.st))]  # fmt: skip
        if pa and not pb:
            port = int(c.a.st["node_port"][pa[0]])
            what = "a 3:1 port" if port == 5 else f"the 2:1 {RES[port]} port"
            out.append((1.5, "port", f"It puts you one road from {what}."))
        if a.road > b.road:
            out.append((0.5 * (a.road - b.road), "road", f"Your longest road goes to {a.road}, against {b.road}."))
        tb_, ta_ = c.b.them.near, c.a.them.near
        if tb_[0] > ta_[0] and tb_[1] >= 0:
            out.append((0.8 * (tb_[0] - ta_[0]) + 0.3, "deny",
                        f"It cuts their road toward {_tiles(c.g0, tb_[1])} ({tb_[0]} dots)."))  # fmt: skip
    return out


def _need(st: dict, p: int) -> tuple[str, list[int]]:
    """The build a player is closest to, and the resources they still lack for it."""
    hand = st[f"p{p}_res"].astype(int)
    best = None
    for b in ("city", "settlement", "dev card"):
        lack = [r for r in range(5) if COST[b][r] > hand[r]]
        short = sum(max(0, COST[b][r] - hand[r]) for r in range(5))
        if best is None or short < best[0]:
            best = (short, b, lack)
    return best[1], best[2]


@rule
def robber_need(c: Ctx) -> list[Reason]:
    """Two robber tiles: the one on a resource they still need for their next build."""
    if c.kind != "robber" or c.alt_kind != "robber":
        return []
    b, lack = _need(c.g0, 1 - c.me)
    ra, rb = int(c.g0["tile_res"][c.best - E.A_ROBBER]), int(c.g0["tile_res"][c.alt - E.A_ROBBER])
    if ra in lack and rb not in lack:
        held = int(c.g0[f"p{1 - c.me}_res"][ra])
        return [(2.0, "their need", f"It blocks {RES[ra]}, which they still need for a {b} (they hold {held}).")]
    return []


@rule
def roll_first(c: Ctx) -> list[Reason]:
    if c.kind != "roll" or c.alt_kind != "knight" or c.b.me.blocked:
        return []
    return [
        (
            0.5,
            "roll first",
            "The robber isn't on you, so the knight keeps: play it after the roll, when you know what you need.",
        )
    ]


@rule
def knight_first(c: Ctx) -> list[Reason]:
    if c.kind != "knight" or c.alt_kind != "roll" or not c.b.me.blocked:
        return []
    t = int(c.g0["robber"])
    name = f"{int(c.g0['tile_num'][t])} {RES[int(c.g0['tile_res'][t])]}"
    txt = f"Playing it before the roll moves the robber off your {name} ({c.b.me.blocked} dots) in time for this roll."
    return [(1.5 * c.b.me.blocked, "knight first", txt)]


@rule
def robber(c: Ctx) -> list[Reason]:
    if c.kind != "robber":
        return []
    t = c.best - E.A_ROBBER

    def hit(st, tile):
        num = PIP.get(int(st["tile_num"][tile]), 0)
        own = [(int(st["node_owner"][n]), int(st["node_level"][n])) for n in TILE_NODES[tile]]
        return num * sum(lv for o, lv in own if o == 1 - c.me), num * sum(lv for o, lv in own if o == c.me)

    th, mine = hit(c.g0, t)
    name = describe(c.g0, int(c.best))["text"].replace("Robber to ", "")
    if c.alt_kind == "robber":
        th2, mine2 = hit(c.g0, c.alt - E.A_ROBBER)
        d = (th - mine) - (th2 - mine2)
        if d <= 0:
            return []
        return [
            (1.2 * d, "robber", f"{name} blocks {th} dots of theirs and {mine} of yours: {d} more, net, than yours.")
        ]
    return [(0.8 * max(1, th - mine), "robber", f"{name} blocks {th} dots of theirs and {mine} of yours.")]


@rule
def cards(c: Ctx) -> list[Reason]:
    if c.lucky or c.kind in ("knight", "buy_dev"):
        return []
    took = c.b.them.hand - c.a.them.hand
    if took.sum() >= 2:
        return [(1.5 * took.sum(), "steal", f"It takes {_res_list(took)} from them.")]
    return []


@rule
def dev_card(c: Ctx) -> list[Reason]:
    if c.kind != "buy_dev":
        return []
    out = []
    unseen = 5 - int(c.g0[f"p{c.me}_dev"][1]) - int(c.g0[f"p{c.me}_played"][1])
    pool = int(c.g0["deck_n"]) + int(c.g0[f"p{1 - c.me}_dev"].sum())
    if pool and (c.b.me.knights or c.b.them.knights):
        out.append(
            (
                1.0,
                "dev",
                f"About {round(100 * unseen / pool)}% to draw a VP card, and knights count toward Largest Army "
                f"({c.b.me.knights} played, they have {c.b.them.knights}).",
            )
        )
    elif pool:
        out.append(
            (1.0, "dev", f"About {round(100 * unseen / pool)}% to draw a VP card, and knights start a Largest Army.")
        )
    if all(c.b.me.eta[b] > 0 for b in ("settlement", "city")):
        out.append((1.5, "dev", "Nothing bigger is affordable, so the cards go to work instead of waiting for a 7."))
    return out


@rule
def trade(c: Ctx) -> list[Reason]:
    if c.kind != "trade":
        return []
    give, get = E.TRADE_PAIRS[c.best - E.A_TRADE]
    r = int(c.g0[f"p{c.me}_ratio"][give])
    return [(0.5, "trade", f"Swaps {r} spare {RES[give]} for the {RES[get]} it's short of.")]


def kind_of(a: int) -> str:
    name = E.action_name(int(a))
    return name.split("(")[0]


def explain(g: E.Game, best: int, alt: int | None = None, top: int = 3) -> dict:
    """Why the advisor prefers ``best`` to ``alt`` (or, with no ``alt``, what ``best`` does) from engine game ``g``
    at the deciding player's turn: up to ``top`` reasons for it, and the biggest thing it gives up."""
    me, g0 = int(g.decision), g.state()
    setup = int(g0["phase"]) in (0, 1)
    c = Ctx(g0, me, int(best), None if alt is None else int(alt), kind_of(best), None if alt is None else kind_of(alt),
            _side(g, best, me, setup), _side(g, alt, me, setup), setup)  # fmt: skip
    found: list[Reason] = []
    for f in RULES:
        try:
            found += f(c)
        except Exception:  # noqa: BLE001  (one broken rule must not cost the rest)
            continue
    pro = sorted((r for r in found if r[0] > 0), key=lambda r: -r[0])
    con = sorted((r for r in found if r[0] < 0), key=lambda r: r[0])
    seen, keep = set(), []
    for w, tag, text in pro:
        if tag not in seen and len(keep) < top:
            seen.add(tag)
            keep.append({"tag": tag, "text": text, "weight": round(w, 1)})
    if not keep:
        close = "close on everything measurable now" if alt is not None else "a quiet move"
        keep.append({"tag": "search", "weight": 0, "text": f"It's {close}: the search prefers it for what follows."})
    out = {
        "best": describe(g0, int(best))["text"], "alt": None if alt is None else describe(g0, int(alt))["text"],
        "reasons": keep, "against": [{"tag": t, "text": x, "weight": round(w, 1)} for w, t, x in con[:1]],
    }  # fmt: skip
    return out
