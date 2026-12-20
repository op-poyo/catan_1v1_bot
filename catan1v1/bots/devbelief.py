"""Belief over the opponent's whole hidden dev-card hand (knight, VP, road building, year of plenty, monopoly).

Everything about the opponent's dev cards is public except their types: when each was bought, and in which
turns they played one. A card held through a turn in which nothing was played is evidence against the types
that get played quickly: each such turn multiplies the odds of type ``t`` by ``1 - RATES[t]``, the chance a
held playable card of that type is played in a turn (measured from net self-play). VP cards are never played,
so long-held cards drift towards VP; a held Monopoly is played less eagerly than a Road Building, and so on.
This generalises jvstokes's VP-only model (one 0.6 factor per turn for every non-VP type).

The posterior over hands (counts per type) is exact: a DP over cards, weighting each type by the cards still
unseen, and excluding hands whose VP cards would already have won. The search samples its worlds from it
(``search_set_dev_belief``, a small patch to jvstokes's engine: ``patches/jvstokes_dev_belief.patch``).
"""

from __future__ import annotations

import ctypes

import numpy as np

from ..external.jvstokes import E

# isort: split
from catan import search as S
from catan import vp_belief as B

DECK = np.array([14, 5, 2, 2, 2])
VP = E.DEV_CARDS.index("vp")
# chance a held, playable card of each type is played in a turn; jvstokes net self-play, 1,024 games
RATES = np.array([0.32, 0.0, 0.59, 0.41, 0.26])
PLAYS = {E.A_KNIGHT, E.A_ROADB, *range(E.A_YOP, E.A_ROLL)}
_OFF = E.glob_index("dev_hidden_op") - E.LAYOUT["glob"]["dev_hidden_op"].start
_G = {k: slice(_OFF + E.LAYOUT["glob"][k].start, _OFF + E.LAYOUT["glob"][k].stop)
      for k in ("dev_me", "dev_new_me", "played_me", "played_op", "dev_hidden_op")}  # fmt: skip
_G1 = {k: E.glob_index(k) for k in ("vp_pub_op", "vp_me", "vp_to_win")}

HAS_DEV_BELIEF = hasattr(S.lib, "search_set_dev_belief")
if HAS_DEV_BELIEF:
    S.lib.search_set_dev_belief.restype = None
    S.lib.search_set_dev_belief.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int8),
                                            ctypes.POINTER(ctypes.c_double), ctypes.c_int]  # fmt: skip


def hand_posterior(ages, pool, public_vp: int, vp_to_win: int = 15, rates=RATES):
    """(hands (k, 5) int8, probs (k,)) for a hidden hand whose cards were held through ``ages`` quiet turns."""
    pool = np.asarray(pool, np.int64)
    keep = np.clip(1.0 - np.asarray(rates, np.float64), 1e-6, 1.0)
    states = {(0, 0, 0, 0, 0): 1.0}
    for a in ages:
        f = keep ** int(a)
        nxt: dict = {}
        for c, w in states.items():
            for t in range(5):
                left = pool[t] - c[t]
                if left > 0:
                    k = c[:t] + (c[t] + 1,) + c[t + 1 :]
                    nxt[k] = nxt.get(k, 0.0) + w * left * f[t]
        states = nxt
    hands = [(c, w) for c, w in states.items() if public_vp + c[VP] < vp_to_win and w > 0]
    if not hands:
        return None
    h = np.array([c for c, _ in hands], np.int8)
    p = np.array([w for _, w in hands])
    return h, p / p.sum()


def obs_view(o: np.ndarray):
    """(unseen pool, hidden count, opponent public VP, VP to win) as seen in one observation row."""
    g = {k: np.rint(o[i] * 5).astype(np.int64) for k, i in _G.items()}
    pool = np.maximum(DECK - g["dev_me"] - g["dev_new_me"] - g["played_me"] - g["played_op"], 0)
    pub, vme, left = (int(round(float(o[i]) * 15)) for i in _G1.values())
    return pool, int(g["dev_hidden_op"][0]), pub, vme + left


class VecDevTimer:
    """Buy/play/end-turn events of both seats in every game of a ``VecEnv`` (all public)."""

    def __init__(self, n: int):
        self.events = [[[], []] for _ in range(n)]
        self.turn = np.zeros(n, np.int64)

    def observe(self, player: np.ndarray, acts: np.ndarray, idx=None) -> None:
        """Call with the deciding seat and chosen action of every live game, before ``env.step``."""
        for i in range(len(acts)) if idx is None else idx:
            s, a = int(player[i]), int(acts[i])
            if a == E.A_END:
                self.events[i][s].append(("end", int(self.turn[i])))
                self.turn[i] += 1
            elif a == E.A_BUYDEV:
                self.events[i][s].append(("buy", int(self.turn[i])))
            elif a in PLAYS:
                self.events[i][s].append(("play", int(self.turn[i])))

    def reset(self, i: int) -> None:
        self.events[i] = [[], []]
        self.turn[i] = 0

    def belief(self, i: int, observer: int, obs_row: np.ndarray, rates=RATES):
        pool, hidden, pub, target = obs_view(obs_row)
        if hidden == 0:
            return None
        ages = sorted(B.card_ages(self.events[i][1 - observer]), reverse=True)[:hidden]
        ages += [0] * (hidden - len(ages))
        return hand_posterior(ages, pool, pub, target, rates)


def set_dev_belief(pool, j: int, belief) -> bool:
    """Make search ``j`` of a jvstokes ``SearchPool`` sample the opponent's hand from ``belief`` (None: uniform)."""
    if not HAS_DEV_BELIEF:
        return False
    if belief is None:
        S.lib.search_set_dev_belief(pool._h, j, None, None, 0)
        return True
    h, p = belief
    h = np.ascontiguousarray(h, np.int8)
    p = np.ascontiguousarray(p, np.float64)
    S.lib.search_set_dev_belief(pool._h, j, h.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                                p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), len(p))  # fmt: skip
    return True
