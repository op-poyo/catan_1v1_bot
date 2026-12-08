"""Train a policy/value network for the RL bot (needs ``pip install -e .[rl]``).

Two stages:

1. ``bc``: behaviour cloning. Play a teacher bot against itself and fit the
   network to its moves (policy head) and to the game results (value head).
2. ``dagger``: dataset aggregation. Let the network play, label the states it
   reaches with the teacher's move, and refit on everything collected so far.
3. ``ppo``: proximal policy optimisation. Play the network against a pool of
   opponents (heuristic, tracker, and itself) and improve it from wins/losses.

Example::

    python -m catan1v1.rl.train bc --games 3000 --out models/bc.pt
    python -m catan1v1.rl.train ppo --init models/bc.pt --iters 200 --out models/rl.pt
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import time

import torch
import torch.nn.functional as F

from ..bots import HeuristicBot, TrackerBot
from ..game import GameState
from ..rules import COLONIST_1V1
from .action_space import ACTION_INDEX, NUM_ACTIONS
from .encoding import encode
from .model import Net, RLBot, load_net, save_net


def _mask_tensor(rows: list) -> torch.Tensor:
    m = torch.zeros(len(rows), NUM_ACTIONS, dtype=torch.bool)
    for i, legal in enumerate(rows):
        m[i, legal] = True
    return m


def _new_game(bots, seed):
    s = GameState(COLONIST_1V1, seed=seed)
    for seat, b in enumerate(bots):
        if b.observes:
            b.new_game(s, seat)
    return s


def _step(s, bots, a):
    before = s.copy() if any(b.observes for b in bots) else None
    s.apply(a)
    for b in bots:
        if b.observes:
            b.observe(before, a, s)


def _teacher(name: str):
    if name == "champion":
        from ..strategies import champion_bot

        return champion_bot()
    return TrackerBot()


def _outcome(s, p) -> float:
    return 0.0 if s.winner is None else (1.0 if s.winner == p else -1.0)


# --------------------------------------------------------------- behaviour cloning
def _bc_worker(args):
    seed, games, teacher, keep = args
    torch.set_num_threads(1)
    rng = random.Random(seed)
    chunks, legal, acts, z = [], [], [], []
    for _ in range(games):
        bots = [_teacher(teacher), _teacher(teacher)]
        s = _new_game(bots, rng.randrange(2**31))
        obs, players = [], []
        while not s.is_over:
            p = s.decider()
            a = bots[p].decide(s)
            legal_idx = [ACTION_INDEX[x] for x in s.legal_actions() if x in ACTION_INDEX]
            if len(legal_idx) > 1 and a in ACTION_INDEX and (keep >= 1 or rng.random() < keep):
                obs.append(encode(s, p))
                legal.append(legal_idx)
                acts.append(ACTION_INDEX[a])
                players.append(p)
            _step(s, bots, a)
        z += [_outcome(s, p) for p in players]
        chunks.append(torch.tensor(obs, dtype=torch.float16))
    return torch.cat(chunks), legal, torch.tensor(acts), torch.tensor(z)


def behaviour_clone(
    games: int,
    out: str,
    workers: int,
    epochs: int,
    hidden: int,
    seed: int = 0,
    teacher: str = "tracker",
    keep: float = 1.0,
) -> Net:
    t0 = time.time()
    chunks = [(seed + i, games // workers + (i < games % workers), teacher, keep) for i in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_bc_worker, chunks)
    obs = torch.cat([p[0] for p in parts])
    legal = [row for p in parts for row in p[1]]
    acts = torch.cat([p[2] for p in parts])
    z = torch.cat([p[3] for p in parts])
    print(f"collected {len(acts)} decisions from {games} games in {time.time() - t0:.0f}s", flush=True)

    torch.manual_seed(seed)
    net = Net(hidden)
    _fit(net, obs, legal, acts, z, epochs)
    save_net(net, out)
    print(f"saved {out}")
    return net


def _fit(net, obs, legal, acts, z, epochs: int, lr: float = 1e-3) -> None:
    """Supervised fit of policy (teacher moves) and value (results); last 5% held out."""
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(acts)
    val = torch.arange(n) >= int(n * 0.95)
    idx_train = torch.nonzero(~val).squeeze(1)
    idx_val = torch.nonzero(val).squeeze(1)
    for ep in range(epochs):
        net.train()
        perm = idx_train[torch.randperm(len(idx_train))]
        for g in opt.param_groups:
            g["lr"] = lr * (0.5 ** (ep / max(1, epochs - 1) * 3))
        for i in range(0, len(perm), 1024):
            b = perm[i : i + 1024]
            logits, v = net(obs[b].float(), _mask_tensor([legal[j] for j in b]))
            loss = F.cross_entropy(logits, acts[b]) + 0.5 * F.mse_loss(v, z[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc, vloss = _bc_eval(net, obs, legal, acts, z, idx_val)
        print(f"epoch {ep + 1}: held-out move match {acc:.1%}, value mse {vloss:.3f}", flush=True)


# ------------------------------------------------------------------------ DAgger
def _dagger_worker(args):
    """Learner plays; a shadow tracker bot labels every learner decision with its own move."""
    state_dict, hidden, seed, games, beta, teacher_name = args
    torch.set_num_threads(1)
    net = Net(hidden)
    net.load_state_dict(state_dict)
    net.eval()
    rng = random.Random(seed)
    chunks, legal, acts, z, results = [], [], [], [], []
    for _ in range(games):
        seat = rng.randrange(2)
        opp = rng.choice([TrackerBot, HeuristicBot, lambda: _teacher(teacher_name)])()
        learner, teacher = RLBot(net=net), _teacher(teacher_name)
        bots = [learner, opp] if seat == 0 else [opp, learner]
        s = _new_game(bots, rng.randrange(2**31))
        teacher.new_game(s, seat)
        obs, n0 = [], len(acts)
        while not s.is_over:
            p = s.decider()
            if p == seat:
                t = teacher.decide(s)
                legal_idx = [ACTION_INDEX[x] for x in s.legal_actions() if x in ACTION_INDEX]
                if len(legal_idx) > 1 and t in ACTION_INDEX:
                    obs.append(encode(s, p))
                    legal.append(legal_idx)
                    acts.append(ACTION_INDEX[t])
                a = t if rng.random() < beta else learner.decide(s)
            else:
                a = opp.decide(s)
            _step(s, bots + [teacher], a)
        z += [_outcome(s, seat)] * (len(acts) - n0)
        results.append(_outcome(s, seat))
        if obs:
            chunks.append(torch.tensor(obs, dtype=torch.float16))
    return torch.cat(chunks), legal, torch.tensor(acts), torch.tensor(z), results


def dagger(
    init: str, out: str, rounds: int, games: int, workers: int, epochs: int, seed: int = 0, teacher: str = "tracker"
) -> Net:
    """Dataset aggregation: retrain on teacher labels for the states the learner itself reaches."""
    net = load_net(init)
    data = None
    ctx = mp.get_context("spawn")
    for rd in range(rounds):
        t0 = time.time()
        beta = 0.5 if rd == 0 else 0.0
        sd = {k: v.clone() for k, v in net.state_dict().items()}
        per = [games // workers + (i < games % workers) for i in range(workers)]
        with ctx.Pool(workers) as pool:
            parts = pool.map(
                _dagger_worker,
                [(sd, net.hidden, seed * 7919 + rd * workers + i, per[i], beta, teacher) for i in range(workers)],
            )
        res = [r for p in parts for r in p[4]]
        new = (
            torch.cat([p[0] for p in parts]),
            [row for p in parts for row in p[1]],
            torch.cat([p[2] for p in parts]),
            torch.cat([p[3] for p in parts]),
        )
        data = (
            new
            if data is None
            else (
                torch.cat([data[0], new[0]]),
                data[1] + new[1],
                torch.cat([data[2], new[2]]),
                torch.cat([data[3], new[3]]),
            )
        )
        score = sum((r + 1) / 2 for r in res) / len(res)
        print(
            f"round {rd + 1}: learner score {score:.1%} over {len(res)} games (beta {beta}), "
            f"{len(new[2])} new labels, {len(data[2])} total ({time.time() - t0:.0f}s)",
            flush=True,
        )
        _fit(net, *data, epochs, lr=5e-4)
        save_net(net, out)
    return net


@torch.no_grad()
def _bc_eval(net, obs, legal, acts, z, idx):
    net.eval()
    hit = se = 0.0
    for i in range(0, len(idx), 4096):
        b = idx[i : i + 4096]
        logits, v = net(obs[b].float(), _mask_tensor([legal[j] for j in b]))
        hit += (logits.argmax(1) == acts[b]).sum().item()
        se += ((v - z[b]) ** 2).sum().item()
    return hit / len(idx), se / len(idx)


# ------------------------------------------------------------------------- PPO
def _ppo_worker(args):
    state_dict, hidden, seed, games, opponents = args
    torch.set_num_threads(1)
    net = Net(hidden)
    net.load_state_dict(state_dict)
    net.eval()
    rng = random.Random(seed)
    trajs, results = [], []
    for _ in range(games):
        kind = rng.choice(opponents)
        seat = rng.randrange(2)
        learners = {seat} if kind != "self" else {0, 1}
        opp = {"heuristic": HeuristicBot, "tracker": TrackerBot}.get(kind)
        bots = [None, None]
        for p in range(2):
            bots[p] = RLBot(net=net, sample=True) if p in learners else opp()
        s = _new_game(bots, rng.randrange(2**31))
        tr = {p: {"obs": [], "legal": [], "act": [], "logp": [], "v": []} for p in learners}
        while not s.is_over:
            p = s.decider()
            if p in learners:
                a, info = bots[p].act(s)
                if info is not None:
                    t = tr[p]
                    t["obs"].append(info[0])
                    t["legal"].append(info[1])
                    t["act"].append(info[2])
                    t["logp"].append(info[3])
                    t["v"].append(info[4])
            else:
                a = bots[p].decide(s)
            _step(s, bots, a)
        for p in learners:
            if tr[p]["act"]:
                tr[p]["z"] = _outcome(s, p)
                trajs.append(tr[p])
        if kind != "self":
            results.append((kind, _outcome(s, seat)))
    return trajs, results


def _advantages(traj, gamma: float, lam: float):
    v = traj["v"] + [0.0]
    n = len(traj["act"])
    adv = [0.0] * n
    last = 0.0
    for t in reversed(range(n)):
        r = traj["z"] if t == n - 1 else 0.0
        delta = r + gamma * v[t + 1] - v[t]
        last = delta + gamma * lam * last
        adv[t] = last
    ret = [a + b for a, b in zip(adv, traj["v"], strict=True)]
    return adv, ret


def ppo(
    init: str,
    out: str,
    iters: int,
    games_per_iter: int,
    workers: int,
    opponents: list,
    lr: float = 1e-4,
    clip: float = 0.15,
    epochs: int = 3,
    gamma: float = 0.995,
    lam: float = 0.95,
    ent_coef: float = 0.003,
    seed: int = 0,
):
    net = load_net(init)
    hidden = net.hidden
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    ctx = mp.get_context("spawn")
    history = []
    with ctx.Pool(workers) as pool:
        for it in range(iters):
            t0 = time.time()
            sd = {k: v.clone() for k, v in net.state_dict().items()}
            per = [games_per_iter // workers + (i < games_per_iter % workers) for i in range(workers)]
            jobs = [(sd, hidden, seed * 100003 + it * workers + i, per[i], opponents) for i in range(workers)]
            parts = pool.map(_ppo_worker, jobs)
            trajs = [t for p in parts for t in p[0]]
            results = [r for p in parts for r in p[1]]
            obs, legal, act, logp, adv, ret = [], [], [], [], [], []
            for t in trajs:
                a, r = _advantages(t, gamma, lam)
                obs += t["obs"]
                legal += t["legal"]
                act += t["act"]
                logp += t["logp"]
                adv += a
                ret += r
            obs = torch.tensor(obs)
            mask = _mask_tensor(legal)
            act = torch.tensor(act)
            old_logp = torch.tensor(logp)
            adv = torch.tensor(adv)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            ret = torch.tensor(ret).clamp(-1, 1)
            net.train()
            n = len(act)
            for _ in range(epochs):
                perm = torch.randperm(n)
                for i in range(0, n, 2048):
                    b = perm[i : i + 2048]
                    logits, v = net(obs[b], mask[b])
                    lp_all = F.log_softmax(logits, -1)
                    lp = lp_all.gather(1, act[b, None]).squeeze(1)
                    ratio = torch.exp(lp - old_logp[b])
                    pg = -torch.min(ratio * adv[b], ratio.clamp(1 - clip, 1 + clip) * adv[b]).mean()
                    p_all = lp_all.exp()
                    ent = -(p_all * lp_all.masked_fill(~mask[b], 0.0)).sum(1).mean()
                    loss = pg + 0.5 * F.mse_loss(v, ret[b]) - ent_coef * ent
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            wins = {}
            for kind, o in results:
                w, g = wins.get(kind, (0.0, 0))
                wins[kind] = (w + (o + 1) / 2, g + 1)
            history.append(wins)
            desc = " ".join(f"{k} {w / g:.0%}/{g}" for k, (w, g) in sorted(wins.items()))
            print(f"iter {it + 1}: {n} decisions, win rate vs {desc} ({time.time() - t0:.0f}s)", flush=True)
            if (it + 1) % 10 == 0 or it + 1 == iters:
                save_net(net, out)
    return net, history


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.train")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bc", help="behaviour cloning from the tracker bot")
    b.add_argument("--games", type=int, default=3000)
    b.add_argument("--epochs", type=int, default=8)
    b.add_argument("--hidden", type=int, default=512)
    b.add_argument("--workers", type=int, default=mp.cpu_count())
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", default="models/bc.pt")
    b.add_argument("--teacher", default="tracker", choices=("tracker", "champion"))
    b.add_argument("--keep", type=float, default=1.0, help="fraction of decisions recorded (decorrelates value data)")
    d = sub.add_parser("dagger", help="DAgger: relabel the learner's own states with the tracker's moves")
    d.add_argument("--init", default="models/bc.pt")
    d.add_argument("--out", default="models/dagger.pt")
    d.add_argument("--rounds", type=int, default=6)
    d.add_argument("--games", type=int, default=800)
    d.add_argument("--epochs", type=int, default=3)
    d.add_argument("--workers", type=int, default=mp.cpu_count())
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--teacher", default="tracker", choices=("tracker", "champion"))
    p = sub.add_parser("ppo", help="PPO fine-tuning against an opponent pool")
    p.add_argument("--init", default="models/bc.pt")
    p.add_argument("--out", default="models/rl.pt")
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--games-per-iter", type=int, default=64)
    p.add_argument("--opponents", default="heuristic,tracker,self")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=mp.cpu_count())
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, mp.cpu_count()))
    if a.cmd == "bc":
        behaviour_clone(a.games, a.out, a.workers, a.epochs, a.hidden, a.seed, a.teacher, a.keep)
    elif a.cmd == "dagger":
        dagger(a.init, a.out, a.rounds, a.games, a.workers, a.epochs, a.seed, a.teacher)
    else:
        ppo(a.init, a.out, a.iters, a.games_per_iter, a.workers, a.opponents.split(","), lr=a.lr, seed=a.seed)


if __name__ == "__main__":
    main()
