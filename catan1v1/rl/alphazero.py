"""AlphaZero-style search and self-play training (needs ``torch``).

The network (``model.Net``) supplies move priors and position values to an
open-loop information-set MCTS: every simulation re-samples the hidden
information (opponent dev cards, deck orders) with ``GameState.determinize``
and the dice are sampled as the simulation walks, so tree nodes are keyed by
the decider and the action rather than by exact states. Leaves are scored by
the value head, with no rollouts.

Self-play trains the policy head towards the search's visit distribution and
the value head towards the game result blended with the search's root value.
Some games are played against the overnight champion heuristic so the network
cannot drift into strategies that only beat itself.

Example::

    python -m catan1v1.rl.alphazero --init models/bc_champ.pt --out models/az.pt --hours 4
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ..bots.base import Bot
from ..game import Action, GameState
from ..game import ActionType as A
from ..rules import COLONIST_1V1
from .action_space import ACTION_INDEX, ACTIONS, NUM_ACTIONS
from .encoding import encode
from .model import Net, RLBot, load_net, save_net

DEFAULT_AZ_MODEL = os.path.join(os.path.dirname(__file__), "..", "..", "models", "az.pt")


class NumpyNet:
    """Single-position inference in numpy, several times faster than torch at batch size 1."""

    def __init__(self, net: Net) -> None:
        sd = {k: v.detach().float().numpy() for k, v in net.state_dict().items()}
        self.w1, self.b1 = sd["body.0.weight"].T.copy(), sd["body.0.bias"]
        self.w2, self.b2 = sd["body.2.weight"].T.copy(), sd["body.2.bias"]
        self.wp, self.bp = sd["pi.weight"].T.copy(), sd["pi.bias"]
        self.wv, self.bv = sd["v.weight"][0].copy(), float(sd["v.bias"][0])

    def __call__(self, obs: list) -> tuple:
        x = np.asarray(obs, dtype=np.float32)
        h = np.maximum(x @ self.w1 + self.b1, 0.0)
        h = np.maximum(h @ self.w2 + self.b2, 0.0)
        return h @ self.wp + self.bp, math.tanh(float(h @ self.wv) + self.bv)


def search_actions(state: GameState) -> list:
    """Legal action indices the search considers (player-trade proposals are left out)."""
    out = []
    for a in state.legal_actions():
        if a.kind == A.PROPOSE_TRADE:
            continue
        i = ACTION_INDEX.get(a)
        if i is not None:
            out.append(i)
    return out


def _priors(logits, acts: list) -> list:
    m = max(logits[i] for i in acts)
    e = [math.exp(logits[i] - m) for i in acts]
    t = sum(e)
    return [x / t for x in e]


class _Node:
    __slots__ = ("children", "n", "w", "player", "logits", "v", "decider")

    def __init__(self, player: int) -> None:
        self.children: dict = {}
        self.n = 0
        self.w = 0.0
        self.player = player  # who chose the action leading here
        self.logits = None
        self.v = 0.0  # value-head estimate for ``decider``
        self.decider = -1


def _skip_forced(s: GameState) -> list:
    acts = search_actions(s)
    while not s.is_over and len(acts) == 1:
        s.apply(ACTIONS[acts[0]], validate=False)
        acts = search_actions(s)
    return acts


class AZSearch:
    def __init__(
        self,
        net: NumpyNet,
        c_puct: float = 1.5,
        fpu: float = 0.2,
        max_depth: int = 30,
        dirichlet: float = 0.3,
        noise_frac: float = 0.25,
        rng: random.Random | None = None,
    ) -> None:
        self.net = net
        self.c = c_puct
        self.fpu = fpu
        self.max_depth = max_depth
        self.alpha = dirichlet
        self.noise_frac = noise_frac
        self.rng = rng or random.Random()

    def _expand(self, node: _Node, s: GameState) -> float:
        d = s.decider()
        node.logits, node.v = self.net(encode(s, d))
        node.decider = d
        return node.v

    def run(self, state: GameState, sims: int, noise: bool = False) -> tuple:
        """Return ``(root_actions, visit_counts, root_value)`` for ``state.decider()``."""
        me = state.decider()
        acts = search_actions(state)
        root = _Node(1 - me)
        self._expand(root, state)
        pri = _priors(root.logits, acts)
        if noise and len(acts) > 1:
            g = [self.rng.gammavariate(self.alpha, 1.0) for _ in acts]
            t = sum(g) or 1.0
            pri = [(1 - self.noise_frac) * p + self.noise_frac * x / t for p, x in zip(pri, g)]
        root_pri = dict(zip(acts, pri))
        for _ in range(sims):
            self._simulate(state, root, me, root_pri)
        visits = [root.children[(me, a)].n if (me, a) in root.children else 0 for a in acts]
        n = sum(visits)
        q = sum(root.children[(me, a)].w for a in acts if (me, a) in root.children) / n if n else root.v
        return acts, visits, q

    def _simulate(self, root_state: GameState, root: _Node, me: int, root_pri: dict) -> None:
        s = root_state.determinize(me, self.rng)
        node, path, depth = root, [], 0
        acts = list(root_pri)
        leaf_v, leaf_p = None, None
        while True:
            if depth:
                acts = _skip_forced(s)
            if s.is_over:
                break
            if not acts:
                leaf_v, leaf_p = node.v, node.decider
                break
            d = s.decider()
            if node.logits is None or depth >= self.max_depth:
                leaf_v, leaf_p = (self._expand(node, s) if node.logits is None else node.v), d
                if depth >= self.max_depth:
                    leaf_v, leaf_p = self.net(encode(s, d))[1], d
                break
            pri = [root_pri[a] for a in acts] if depth == 0 else _priors(node.logits, acts)
            kids = [node.children.get((d, a)) for a in acts]
            total = sum(k.n for k in kids if k is not None)
            parent_q = node.v if node.decider == d else -node.v
            sq = math.sqrt(total + 1)
            best, best_u = 0, -1e9
            for j, (p, k) in enumerate(zip(pri, kids)):
                if k is None or k.n == 0:
                    q, n = parent_q - self.fpu, 0
                else:
                    q, n = k.w / k.n, k.n
                u = q + self.c * p * sq / (1 + n)
                if u > best_u:
                    best, best_u = j, u
            a = acts[best]
            child = kids[best]
            if child is None:
                child = _Node(d)
                node.children[(d, a)] = child
            s.apply(ACTIONS[a], validate=False)
            path.append(child)
            node = child
            depth += 1
        for nd in path:
            if s.is_over:
                val = 0.0 if s.winner is None else (1.0 if s.winner == nd.player else -1.0)
            else:
                val = leaf_v if leaf_p == nd.player else -leaf_v
            nd.n += 1
            nd.w += val


class AZBot(Bot):
    """Plays by network-guided search; ``sims=0`` plays the raw policy."""

    name = "az"

    def __init__(self, path: str | None = None, net: Net | None = None, sims: int = 64, seed: int | None = None):
        self.path = path or DEFAULT_AZ_MODEL
        self.net = net
        self.sims = sims
        self.seed = seed
        self._np = None
        self._search = None

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_np"] = d["_search"] = None
        if self.path and os.path.exists(self.path):
            d["net"] = None
        return d

    def _ensure(self) -> AZSearch:
        if self._search is None:
            if self.net is None:
                self.net = load_net(self.path)
            self._np = NumpyNet(self.net)
            self._search = AZSearch(self._np, rng=random.Random(self.seed))
        return self._search

    def decide(self, state: GameState) -> Action:
        acts = search_actions(state)
        if not acts:
            return state.legal_actions()[0]
        if len(acts) == 1:
            return ACTIONS[acts[0]]
        search = self._ensure()
        if self.sims <= 0:
            logits, _ = self._np(encode(state, state.decider()))
            return ACTIONS[max(acts, key=lambda i: logits[i])]
        acts, visits, _ = search.run(state, self.sims)
        return ACTIONS[acts[max(range(len(acts)), key=lambda j: visits[j])]]


# ------------------------------------------------------------------ self-play
def _single_threaded_blas() -> None:
    """Pool workers inherit this; multi-threaded BLAS makes batch-1 matvecs ~25x slower."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"


def _selfplay_worker(args):
    state_dict, hidden, seed, games, cfg = args
    torch.set_num_threads(1)
    from ..strategies import champion_bot

    net = Net(hidden)
    net.load_state_dict(state_dict)
    rng = random.Random(seed)
    search = AZSearch(NumpyNet(net), rng=rng)
    obs, legal, pis, zs, qs, results = [], [], [], [], [], []
    for _ in range(games):
        vs_champ = rng.random() < cfg["champ_frac"]
        seat = rng.randrange(2)
        opp = champion_bot() if vs_champ else None
        s = GameState(COLONIST_1V1, seed=rng.randrange(2**31))
        recs = []
        moves = [0, 0]
        while not s.is_over:
            d = s.decider()
            if opp is not None and d != seat:
                s.apply(opp.decide(s), validate=False)
                continue
            acts = search_actions(s)
            if len(acts) <= 1:
                s.apply(ACTIONS[acts[0]] if acts else s.legal_actions()[0], validate=False)
                continue
            full = rng.random() < cfg["full_frac"]
            acts, visits, q = search.run(s, cfg["sims"] if full else cfg["fast_sims"], noise=full)
            if full:
                n = sum(visits)
                recs.append((encode(s, d), acts, [v / n for v in visits], q, d))
            if moves[d] < cfg["temp_moves"]:
                j = rng.choices(range(len(acts)), weights=[v + 1e-3 for v in visits])[0]
            else:
                j = max(range(len(acts)), key=lambda k: visits[k])
            moves[d] += 1
            s.apply(ACTIONS[acts[j]], validate=False)
        for o, lg, pi, q, d in recs:
            obs.append(o)
            legal.append(lg)
            pis.append(pi)
            qs.append(q)
            zs.append(0.0 if s.winner is None else (1.0 if s.winner == d else -1.0))
        if vs_champ:
            results.append(0.5 if s.winner is None else float(s.winner == seat))
    t = torch.tensor(obs, dtype=torch.float16) if obs else torch.zeros(0, 1, dtype=torch.float16)
    return t, legal, pis, torch.tensor(zs), torch.tensor(qs), results


def _eval_worker(args):
    state_dict, hidden, seed, games, sims = args
    torch.set_num_threads(1)
    from ..strategies import champion_bot

    net = Net(hidden)
    net.load_state_dict(state_dict)
    rng = random.Random(seed)
    score = 0.0
    for g in range(games):
        bot = AZBot(net=net, sims=sims, seed=rng.randrange(2**31)) if sims > 0 else RLBot(net=net)
        bots = [bot, champion_bot()] if g % 2 == 0 else [champion_bot(), bot]
        seat = g % 2
        s = GameState(COLONIST_1V1, seed=seed * 100_003 + g // 2)
        while not s.is_over:
            s.apply(bots[s.decider()].decide(s), validate=False)
        score += 0.5 if s.winner is None else float(s.winner == seat)
    return score, games


def _wilson(p: float, n: int) -> tuple:
    z = 1.96
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def evaluate(net: Net, games: int, sims: int, workers: int, seed: int) -> tuple:
    _single_threaded_blas()
    sd = {k: v.clone() for k, v in net.state_dict().items()}
    per = [games // workers // 2 * 2] * workers
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_eval_worker, [(sd, net.hidden, seed + i, per[i], sims) for i in range(workers)])
    sc = sum(p[0] for p in parts)
    n = sum(p[1] for p in parts)
    return sc / n, n


def _train_steps(net, opt, buf, steps: int, batch: int, value_mix: float) -> tuple:
    obs, legal, pis, zs, qs = buf
    net.train()
    n = len(legal)
    tot_p = tot_v = 0.0
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,))
        mask = torch.zeros(batch, NUM_ACTIONS, dtype=torch.bool)
        target = torch.zeros(batch, NUM_ACTIONS)
        for r, i in enumerate(idx.tolist()):
            mask[r, legal[i]] = True
            target[r, legal[i]] = torch.tensor(pis[i])
        logits, v = net(obs[idx].float(), mask)
        lp = torch.log_softmax(logits, -1).masked_fill(~mask, 0.0)
        loss_p = -(target * lp).sum(1).mean()
        vt = (1 - value_mix) * zs[idx] + value_mix * qs[idx]
        loss_v = F.mse_loss(v, vt)
        loss = loss_p + loss_v
        opt.zero_grad()
        loss.backward()
        opt.step()
        tot_p += loss_p.item()
        tot_v += loss_v.item()
    net.eval()
    return tot_p / steps, tot_v / steps


def train(
    init: str,
    out: str,
    hours: float,
    games_per_iter: int,
    workers: int,
    sims: int = 64,
    fast_sims: int = 16,
    full_frac: float = 0.25,
    champ_frac: float = 0.25,
    temp_moves: int = 12,
    buffer_size: int = 400_000,
    reuse: float = 4.0,
    batch: int = 512,
    lr: float = 3e-4,
    value_mix: float = 0.5,
    eval_every: int = 5,
    eval_games: int = 400,
    eval_sims: int = 32,
    seed: int = 0,
) -> Net:
    _single_threaded_blas()
    net = load_net(init)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    cfg = dict(sims=sims, fast_sims=fast_sims, full_frac=full_frac, champ_frac=champ_frac, temp_moves=temp_moves)
    deadline = time.time() + hours * 3600
    buf = None
    ctx = mp.get_context("spawn")
    it = 0
    if eval_every:
        sc, n = evaluate(net, eval_games, eval_sims, workers, 900_000)
        lo, hi = _wilson(sc, n)
        print(f"iter 0: az({eval_sims}) vs champion {sc:.1%} ({lo:.1%}-{hi:.1%}, {n} games)", flush=True)
    while time.time() < deadline:
        it += 1
        t0 = time.time()
        sd = {k: v.clone() for k, v in net.state_dict().items()}
        per = [games_per_iter // workers + (i < games_per_iter % workers) for i in range(workers)]
        with ctx.Pool(workers) as pool:
            parts = pool.map(
                _selfplay_worker,
                [(sd, net.hidden, seed * 7919 + it * workers + i, per[i], cfg) for i in range(workers)],
            )
        new = [
            torch.cat([p[0] for p in parts if len(p[1])]),
            [x for p in parts for x in p[1]],
            [x for p in parts for x in p[2]],
            torch.cat([p[3] for p in parts]),
            torch.cat([p[4] for p in parts]),
        ]
        res = [r for p in parts for r in p[5]]
        if buf is None:
            buf = new
        else:
            buf = [torch.cat([buf[0], new[0]]), buf[1] + new[1], buf[2] + new[2],
                   torch.cat([buf[3], new[3]]), torch.cat([buf[4], new[4]])]  # fmt: skip
        if len(buf[1]) > buffer_size:
            k = len(buf[1]) - buffer_size
            buf = [buf[0][k:], buf[1][k:], buf[2][k:], buf[3][k:], buf[4][k:]]
        t1 = time.time()
        steps = max(1, int(len(new[1]) * reuse / batch))
        lp, lv = _train_steps(net, opt, buf, steps, batch, value_mix)
        save_net(net, out)
        champ = f", vs champion in self-play {sum(res) / len(res):.1%} of {len(res)}" if res else ""
        print(
            f"iter {it}: {games_per_iter} games, {len(new[1])} positions (buffer {len(buf[1])}){champ}; "
            f"policy loss {lp:.3f} value loss {lv:.3f}; play {t1 - t0:.0f}s train {time.time() - t1:.0f}s",
            flush=True,
        )
        if eval_every and it % eval_every == 0:
            sc, n = evaluate(net, eval_games, eval_sims, workers, 900_000 + it)
            lo, hi = _wilson(sc, n)
            print(f"iter {it}: az({eval_sims}) vs champion {sc:.1%} ({lo:.1%}-{hi:.1%}, {n} games)", flush=True)
            save_net(net, out.replace(".pt", f"_it{it}.pt"))
    return net


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.alphazero")
    ap.add_argument("--init", default="models/bc_champ.pt")
    ap.add_argument("--out", default="models/az.pt")
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--games-per-iter", type=int, default=400)
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--fast-sims", type=int, default=16)
    ap.add_argument("--champ-frac", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--eval-games", type=int, default=400)
    ap.add_argument("--eval-sims", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, mp.cpu_count()))
    train(
        a.init, a.out, a.hours, a.games_per_iter, a.workers, sims=a.sims, fast_sims=a.fast_sims,
        champ_frac=a.champ_frac, lr=a.lr, eval_every=a.eval_every, eval_games=a.eval_games,
        eval_sims=a.eval_sims, seed=a.seed,
    )  # fmt: skip


if __name__ == "__main__":
    main()
