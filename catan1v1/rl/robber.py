"""Robber tiles that are never worth choosing: another legal tile is at least as good on every count."""

from __future__ import annotations

import numpy as np

from ..external.jvstokes import E


def _offset(name: str) -> int:
    o = 0
    for n, k in E.STATE_FIELDS:
        if n == name:
            return o
        o += k
    raise KeyError(name)


PHASE, ROBBER = _offset("phase"), E.PHASES.index("robber")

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
    (about 7% of robber moves in self-play at 200 sims, against 2% for the net alone)."""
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


def upgrade(env, idx: np.ndarray, acts: np.ndarray, mask: np.ndarray, player: np.ndarray) -> np.ndarray:
    """``acts`` with each robber move in ``idx`` swapped for a tile that beats it on every count, if any."""
    acts = acts.copy()
    st = env.get_flat_states(idx)
    for j, i in enumerate(idx):
        if st[j, PHASE] != ROBBER or not (E.A_ROBBER <= acts[j] < E.A_BUYDEV):
            continue
        p = np.zeros(E.NUM_ACTIONS)
        p[E.A_ROBBER : E.A_BUYDEV] = 1e-6 * (mask[i, E.A_ROBBER : E.A_BUYDEV] > 0)
        p[acts[j]] = 1.0
        acts[j] = int(np.argmax(drop_dominated_robber(p, E.decode_state(st[j]), int(player[i]))))
    return acts
