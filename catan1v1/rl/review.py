"""Decision audit: where does a net lose games, by kind of decision?

``play``: the net plays jvstokes's raw net (plain, seats alternating). It records per-game style stats (VP sources,
turns, hand size when ending the turn, discards, trades, opening resource coverage) and samples the net's own
decisions, tagged by phase and situation (contested spot, big hand, endgame, ...).

``audit``: each sampled position gets the net's plain move, its move under search at play budgets, and an oracle
(a deep search with the same net). Where plain and oracle differ, both moves are scored by paired rollouts
(plain net on both sides, same dice streams for both moves), so the oracle's preference is checked against game
results, not only against the net's own value head. Per category it reports how often the decision comes up per
game, how often each player disagrees with the oracle, the rollout gain of the oracle's move, and the implied win
rate lost per game.

  python -m catan1v1.rl.review play --model models/hexL.pt --games 1000 --out runs/review/pos.npz
  python -m catan1v1.rl.review audit --model models/hexL.pt --pos runs/review/pos.npz --out runs/review/audit.json
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import torch

from ..external.jvstokes import E
from . import hexzero as H
from . import jvsearch as J
from . import probes as P
from .gpu import DEV
from .jvsearch import TorchEvaluator

# isort: split
from catan import distill as DI
from catan import search as S
from catan.setup_rollout import mover_values

PHASES = E.PHASES
KINDS = (("settle", E.A_SETTLE), ("city", E.A_CITY), ("road", E.A_ROAD), ("robber", E.A_ROBBER),
         ("buydev", E.A_BUYDEV), ("trade", E.A_TRADE), ("knight", E.A_KNIGHT), ("roadb", E.A_ROADB),
         ("yop", E.A_YOP), ("mono", E.A_MONO), ("roll", E.A_ROLL), ("end", E.A_END),
         ("discard", E.A_DISCARD))  # fmt: skip
STARTS = np.array([lo for _, lo in KINDS])


def kind(a: int) -> str:
    return KINDS[int(np.searchsorted(STARTS, a, side="right")) - 1][0]


def vp(s: dict, q: int) -> int:
    return int(s[f"p{q}_n_settle"] + 2 * s[f"p{q}_n_city"] + 2 * (s["lr_holder"] == q) + 2 * (s["la_holder"] == q)
               + s[f"p{q}_dev"][1] + s[f"p{q}_dev_new"][1])  # fmt: skip


def tags(s: dict) -> list[str]:
    p, ph = int(s["decision"]), PHASES[int(s["phase"])]
    out = [ph]
    if ph in ("main", "pre_roll"):
        out += [t for t in P.classify(s) if t != "drought"]
        mine, theirs = P.reach(s, p, 2), P.reach(s, 1 - p, 2)
        if any(theirs.get(n, 9) <= 1 and mine.get(n, 9) <= 2 for n in P.open_spots(s)):
            out.append("race")
        if int(s[f"p{p}_res"].sum()) >= 8:
            out.append("hand8+")
        if max(vp(s, 0), vp(s, 1)) >= 11:
            out.append("endgame")
        if vp(s, 1 - p) - vp(s, p) >= 3:
            out.append("behind3+")
    if ph == "setup_settle":
        out.append(f"setup{int(s['setup_step'])}")
    return out


def coverage(s: dict, q: int) -> int:
    return int((P.production(s, q) > 0).sum())


def play(a) -> None:
    net = H.load(a.model).eval().to(DEV)
    jv = H._JVNet().eval()
    rng = np.random.default_rng(a.seed)
    n = a.games
    gs = [E.Game(seed=a.seed + i) for i in range(n)]
    seat = np.arange(n) % 2  # our seat
    live = np.ones(n, bool)
    st = {k: np.zeros((n, 2)) for k in ("discarded_cards", "trades", "buydev", "knights", "ends", "hand_at_end")}
    cover = np.full((n, 2), -1)
    pos, info = [], []
    with torch.no_grad():
        while live.any():
            idx = np.flatnonzero(live)
            for i in idx:
                while not gs[i].over and gs[i].legal().sum() == 1:
                    gs[i].apply(int(np.flatnonzero(gs[i].legal())[0]))
            idx = [i for i in idx if not gs[i].over]
            for i in np.flatnonzero(live):
                if gs[i].over:
                    live[i] = False
            if not idx:
                break
            dec = np.array([gs[i].decision for i in idx])
            ours = dec == seat[idx]
            acts = {}
            for who, m in ((net, ours), (jv, ~ours)):
                sel = [idx[k] for k in np.flatnonzero(m)]
                if not sel:
                    continue
                o = torch.from_numpy(np.stack([gs[i].obs(gs[i].decision, version=2) for i in sel]).astype(np.float32))
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                    lg = who(o.to(DEV))[0].float().cpu().numpy()
                for k, i in enumerate(sel):
                    lk = np.where(gs[i].legal().astype(bool), lg[k], -np.inf)
                    acts[i] = int(lk.argmax())
            for k, i in enumerate(idx):
                g, x, q = gs[i], acts[i], int(dec[k])
                ph = PHASES[g.phase]
                if ph == "pre_roll" and cover[i, q] < 0:
                    s = g.state()
                    cover[i] = [coverage(s, 0), coverage(s, 1)]
                if ours[k]:
                    p_s = 1.0 if ph == "setup_settle" else a.p_sample
                    if rng.random() < p_s:
                        s = g.state()
                        pos.append(E.encode_state(s))
                        info.append({"game": int(i), "p": p_s, "tags": tags(s)})
                kd = kind(x)
                if kd == "discard":
                    st["discarded_cards"][i, q] += 1
                elif kd == "trade":
                    st["trades"][i, q] += 1
                elif kd == "buydev":
                    st["buydev"][i, q] += 1
                elif kd == "knight":
                    st["knights"][i, q] += 1
                elif kd == "end":
                    st["ends"][i, q] += 1
                    st["hand_at_end"][i, q] += int(g.state()[f"p{q}_res"].sum())
                g.apply(x)
    fin = [g.state() for g in gs]
    win = np.array([g.winner for g in gs])
    ours_won = (win == seat).astype(float)
    res = {"games": n, "rate": float(ours_won.mean()), "positions": len(pos)}
    side = {"us": seat, "jv": 1 - seat}
    for name, q in side.items():
        r = np.arange(n)
        f = {
            "settlements": np.mean([fin[i][f"p{q[i]}_n_settle"] for i in r]),
            "cities": np.mean([fin[i][f"p{q[i]}_n_city"] for i in r]),
            "road_len": np.mean([fin[i][f"p{q[i]}_road_len"] for i in r]),
            "longest_road": np.mean([fin[i]["lr_holder"] == q[i] for i in r]),
            "largest_army": np.mean([fin[i]["la_holder"] == q[i] for i in r]),
            "vp_cards": np.mean([fin[i][f"p{q[i]}_dev"][1] + fin[i][f"p{q[i]}_dev_new"][1] for i in r]),
            "final_vp": np.mean([vp(fin[i], q[i]) for i in r]),
        }
        for k, v in st.items():
            f[k] = float(v[r, q].mean())
        f["hand_at_end"] = float(st["hand_at_end"][r, q].sum() / max(1, st["ends"][r, q].sum()))
        c = cover[r, q]
        f["opening_resources"] = {int(k): int((c == k).sum()) for k in np.unique(c)}
        res[name] = {k: (round(float(v), 3) if not isinstance(v, dict) else v) for k, v in f.items()}
    c = cover[np.arange(n), seat]
    res["rate_by_opening_resources"] = {int(k): [round(float(ours_won[c == k].mean()), 3), int((c == k).sum())]
                                        for k in np.unique(c)}  # fmt: skip
    res["turns"] = float(np.mean([s["turn"] for s in fin]))
    np.savez_compressed(a.out, states=np.stack(pos), info=np.array(json.dumps(info)))
    print(json.dumps(res, indent=1))
    with open(a.out.replace(".npz", "_play.json"), "w") as f:
        json.dump(res, f, indent=1)


def audit(a) -> None:
    d = np.load(a.pos)
    states, info = d["states"], json.loads(str(d["info"]))
    rng = np.random.default_rng(a.seed)
    if a.max_pos and len(states) > a.max_pos:  # keep up to a quarter setup positions, subsample the rest
        groups = [[i for i, x in enumerate(info) if ("setup_settle" in x["tags"]) == su] for su in (True, False)]
        k_setup = min(len(groups[0]), a.max_pos // 4)
        keep, frac = [], {}
        for grp, k in zip(groups, (k_setup, min(len(groups[1]), a.max_pos - k_setup))):
            pick = rng.choice(grp, k, replace=False) if k < len(grp) else np.array(grp, int)
            keep += [int(i) for i in pick]
            frac.update({int(i): k / max(1, len(grp)) for i in pick})
        keep.sort()
        states, info = states[keep], [dict(info[i], p=info[i]["p"] * frac[i]) for i in keep]
    n_games = a.games
    net = H.load(a.model).eval().to(DEV)
    ev = TorchEvaluator(net)
    gs = P.games_from(states)
    m = np.stack([g.legal() for g in gs]).astype(bool)
    multi = m.sum(1) > 1
    gs, states, m = [g for g, k in zip(gs, multi) if k], states[multi], m[multi]
    info = [x for x, k in zip(info, multi) if k]
    t0 = time.time()
    plain = P.plain_actions(net, gs)

    def run(spec):
        acts, res = [], []
        for i in range(0, len(gs), a.batch):
            part = gs[i : i + a.batch]
            pool = S.SearchPool(len(part), J.search_config(f"{spec},threads={a.threads}"))
            for j, g in enumerate(part):
                pool.set_root(j, g, g.decision)
            pool.run(ev)
            for j in range(len(part)):
                res.append(dict(pool.result(j), root_value=pool.stats(j)["root_value"]))
                acts.append(res[-1]["action"])
        return np.array(acts), res

    chosen = {"plain": plain}
    for spec in a.players.split(","):
        chosen[spec] = run(spec)[0]
    ores = run(a.oracle)[1]
    print(f"searches done [{time.time() - t0:.0f}s]", flush=True)
    o = np.stack([g.obs(g.decision, version=2) for g in gs]).astype(np.float32)
    with torch.no_grad():
        prior = net(torch.from_numpy(o).to(DEV))[0].float().cpu().numpy()
    qc = DI.completed_q(np.stack([r["q"] for r in ores]), np.stack([r["visits"] for r in ores]), prior, m,
                        np.array([r["root_value"] for r in ores]))  # fmt: skip
    qc = np.where(m, qc, -np.inf)
    best = qc.argmax(1)
    # rollout check where any player disagrees with the oracle: value of each distinct move, paired dice streams
    gain = {k: np.full(len(gs), np.nan) for k in chosen}
    dis = np.flatnonzero(np.any([chosen[k] != best for k in chosen], 0))
    if a.rollouts and len(dis):
        cand = sorted({(int(i), int(x)) for i in dis for x in [best[i]] + [chosen[k][i] for k in chosen]})
        ci = np.array([c[0] for c in cand])
        acts = np.array([c[1] for c in cand])
        vals = mover_values(ev, states[ci], acts, a.rollouts, seed=a.seed, num_envs=a.envs, threads=a.threads)
        val = dict(zip(cand, vals))
        for k in chosen:
            for i in dis:
                gain[k][i] = (val[(int(i), int(best[i]))] - val[(int(i), int(chosen[k][i]))]) / 2
    print(f"rollouts done [{time.time() - t0:.0f}s]", flush=True)
    cats = defaultdict(list)
    for i, x in enumerate(info):
        for t in x["tags"]:
            cats[t].append(i)
        if "main" in x["tags"]:
            cats[f"main→{kind(best[i])}"].append(i)
    cats["all"] = list(range(len(gs)))
    out = {}
    for c, ix in sorted(cats.items(), key=lambda kv: -len(kv[1])):
        ix = np.array(ix)
        w = 1 / np.array([info[i]["p"] for i in ix])
        row = {"n": len(ix), "per_game": round(float(w.sum() / n_games), 2)}
        for k, ch in chosen.items():
            dis_k = ch[ix] != best[ix]
            reg = qc[ix, best[ix]] - qc[ix, ch[ix]]
            g = np.where(dis_k, gain[k][ix], 0.0)
            ok = ~np.isnan(g)
            row[k] = {
                "agree": round(float(1 - dis_k.mean()), 3),
                "regret_q": round(float(reg.mean()), 4),
                "rollout_gain_when_differs": round(float(np.nanmean(gain[k][ix][dis_k])), 4) if dis_k.any() else 0.0,
                "win_lost_per_game": round(float((w[ok] * g[ok]).sum() / n_games), 4),
            }
        out[c] = row
    print(json.dumps(out, indent=1))
    with open(a.out, "w") as f:
        json.dump({"oracle": a.oracle, "rollouts": a.rollouts, "categories": out}, f, indent=1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.review")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--model", default="models/hexL.pt")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--p-sample", type=float, default=0.03, help="share of the net's non-setup decisions kept")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/review/pos.npz")
    q = sub.add_parser("audit")
    q.add_argument("--model", default="models/hexL.pt")
    q.add_argument("--pos", default="runs/review/pos.npz")
    q.add_argument("--games", type=int, default=1000, help="games the positions came from (for per-game rates)")
    q.add_argument("--max-pos", type=int, default=3000)
    q.add_argument("--players", default="sims=200,sims=2048", help="searches to score besides the plain net")
    q.add_argument("--oracle", default="sims=8192")
    q.add_argument("--rollouts", type=int, default=256)
    q.add_argument("--batch", type=int, default=512)
    q.add_argument("--envs", type=int, default=4096)
    q.add_argument("--threads", type=int, default=32)
    q.add_argument("--seed", type=int, default=1)
    q.add_argument("--out", default="runs/review/audit.json")
    a = ap.parse_args(argv)
    play(a) if a.cmd == "play" else audit(a)


if __name__ == "__main__":
    main()
