"""Exact check for a win this turn: a depth-first search over the mover's own deterministic moves.

Only moves whose outcome is known are followed: builds, bank/port trades, Year of Plenty and Road Building, and
Knights (a Knight can take Largest Army; the robber move after it ends the line, as the steal is random). Rolling,
buying a dev card, Monopoly (it depends on the opponent's hidden hand) and ending the turn are never part of a line.
"""

from __future__ import annotations

import sys

import numpy as np

from ..core import engine as E

PRE_ROLL, MAIN, ROBBER, FREE_ROAD = (E.PHASES.index(p) for p in ("pre_roll", "main", "robber", "free_road"))
_SKIP = np.zeros(E.NUM_ACTIONS, bool)
_SKIP[[E.A_END, E.A_ROLL, E.A_BUYDEV]] = True
_SKIP[E.A_MONO : E.A_ROLL] = True
_SKIP[E.A_DISCARD :] = True
# builds first (they score), then what makes builds possible
_ORDER = np.argsort(
    np.select(
        [np.arange(E.NUM_ACTIONS) < E.A_ROAD, np.arange(E.NUM_ACTIONS) < E.A_ROBBER],
        [0, 1],
        default=2,
    ),
    kind="stable",
)


_OFF: dict[str, slice] = {}
_o = 0
for _n, _k in E.STATE_FIELDS:
    _OFF[_n] = slice(_o, _o + _k)
    _o += _k
_SHARED = ("node_owner", "node_level", "edge_owner", "bank", "phase", "cur", "dev_played", "free_roads", "robber")
_KEY = [
    np.r_[tuple(np.arange(_OFF[f].start, _OFF[f].stop) for f in (f"p{p}_res", f"p{p}_dev", f"p{p}_played") + _SHARED)]
    for p in (0, 1)
]


def _flat(g: E.Game) -> np.ndarray:
    return g.flat() if hasattr(g, "flat") else np.asarray(sys.modules[type(g).__module__].encode_state(g.state()))


def _hopeless(s: np.ndarray, me: int, need: int) -> bool:
    """True when even turning every card into points could not reach the target (a cheap bound, never wrong)."""
    cards = int(s[_OFF[f"p{me}_res"]].sum())
    dev = s[_OFF[f"p{me}_dev"]]
    free = not s[_OFF["dev_played"]][0]
    bonus = 0 if s[_OFF["lr_holder"]][0] == me else 2
    if s[_OFF["la_holder"]][0] != me and dev[0] > 0 and free:
        bonus += 2
    yop = 2 if dev[3] > 0 and free else 0
    return need > (cards + yop) // 4 + bonus


def win_line(g: E.Game, max_nodes: int = 20000, first: range | None = None) -> list[int] | None:
    """Moves for ``g.decision`` that win the game this turn without any luck, or None (also when the search ran out).

    ``first`` limits the opening move, e.g. to the Year of Plenty picks while that card is being played."""
    me = g.decision
    cur = _OFF["cur"].start
    if g.over or g.phase not in (PRE_ROLL, MAIN, ROBBER, FREE_ROAD) or _flat(g)[cur] != me:
        return None
    goal = g.config.vp_to_win
    need = goal - g.total_vp(me)
    if need <= 0 or _hopeless(_flat(g), me, need):
        return None
    seen: set[bytes] = set()
    budget = [max_nodes]

    def dfs(h: E.Game, line: list[int]) -> list[int] | None:
        if budget[0] <= 0:
            return None
        budget[0] -= 1
        m = h.legal().astype(bool) & ~_SKIP
        if first is not None and not line:
            m &= np.isin(np.arange(len(m)), first)
        for a in _ORDER[m[_ORDER]]:
            c = h.clone()
            c.apply(int(a))
            if c.over:
                return line + [int(a)] if c.winner == me else None
            if E.A_ROBBER <= a < E.A_BUYDEV or c.decision != me:
                continue
            f = _flat(c)
            if f[cur] != me:
                continue
            k = f[_KEY[me]].tobytes()
            if k in seen:
                continue
            seen.add(k)
            if _hopeless(f, me, goal - c.total_vp(me)):
                continue
            r = dfs(c, line + [int(a)])
            if r is not None:
                return r
        return None

    return dfs(g, [])


def after_roll_line(g: E.Game, max_nodes: int = 20000) -> list[int] | None:
    """Before the roll: roll, then a line that wins this turn whatever comes up, or None.

    A roll only adds cards, and a 7 costs none while the hand is within the discard limit, so a line that works
    with the current hand still works after rolling (barring the roll emptying the bank of a card the line takes)."""
    if g.over or g.phase != PRE_ROLL:
        return None
    st = g.state()
    me = int(st["decision"])
    if int(st["cur"]) != me or int(np.sum(st[f"p{me}_res"])) > g.config.discard_limit:
        return None
    st["phase"] = MAIN
    h = type(g)(config=g.config)
    h.set_state(st)
    line = win_line(h, max_nodes)
    return [E.A_ROLL] + line if line else None


def first_moves(env, idx: np.ndarray, max_nodes: int = 20000) -> np.ndarray:
    """For each env in ``idx`` of a vectorised env: the first move of a sure win this turn, or -1."""
    out = np.full(len(idx), -1, np.int64)
    st = env.get_flat_states(idx)
    ph, cur = _OFF["phase"].start, _OFF["cur"].start
    for j in range(len(idx)):
        if st[j, ph] not in (PRE_ROLL, MAIN, ROBBER, FREE_ROAD) or _hopeless(st[j], int(st[j, cur]), 1):
            continue
        eng = sys.modules[type(env).__module__]  # whichever engine the env runs on
        g = eng.Game(config=env.config)
        g.set_state(eng.decode_state(st[j]))
        line = win_line(g, max_nodes)
        if line:
            out[j] = line[0]
    return out
