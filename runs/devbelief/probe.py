"""Hidden-dev-card positions: does whole-hand belief (timing) move the search toward what it does knowing the hand?

Plays jvstokes raw-net games. At every move where the mover's opponent holds hidden dev cards and could be within
``gap`` VP of winning if they were all VP cards, runs our search three ways: uniform hand sampling, ``belief=dev``,
and an oracle that knows the hand (twice, for a noise floor). Reports agreement with the oracle's move and the
oracle-Q regret of each move, split by whether the hidden hand holds a VP card, a Monopoly, both or neither.
"""

import argparse
import json
import sys

import numpy as np

from catan1v1.bots import devbelief as DB
from catan1v1.external.jvstokes import E
from catan1v1.rl import hexzero as H
from catan1v1.rl.azloop import critical
from catan1v1.rl.jvsearch import TorchEvaluator, search_config

# isort: split
from catan import search as S  # jvstokes is on sys.path via catan1v1.external.jvstokes

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/hexL_best.pt")
ap.add_argument("--games", type=int, default=256)
ap.add_argument("--sims", type=int, default=512)
ap.add_argument("--gap", type=int, default=2)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", default="runs/devbelief/probe.json")
a = ap.parse_args()

net, jv = H.load(a.model).eval(), H._JVNet().eval()
ev = TorchEvaluator(net)
sp = S.SearchPlayer(ev, search_config(f"sims={a.sims}", threads=8), max_searches=a.games)
env = E.VecEnv(a.games, seed=a.seed, threads=8)
obs, mask, player = env.reset()
timer = DB.VecDevTimer(a.games)
done_g = np.zeros(a.games, bool)
KN, VP, MO = (E.DEV_CARDS.index(k) for k in ("knight", "vp", "monopoly"))
rows = []


def run(idx, beliefs):
    for j, b in enumerate(beliefs):
        DB.set_dev_belief(sp.pool, j, b)
    sp(env, obs, mask, idx)
    return [sp.pool.result(j) for j in range(len(idx))]


while not done_g.all():
    free = ~done_g & (mask.sum(1) >= 2)
    idx = np.flatnonzero(free & critical(obs, a.gap))
    if len(idx):
        true, bel = [], []
        for i in idx:
            st, o = env.get_state(int(i)), 1 - int(player[i])
            true.append((np.add(st[f"p{o}_dev"], st[f"p{o}_dev_new"]).astype(np.int8)[None], np.ones(1)))
            bel.append(timer.belief(int(i), int(player[i]), obs[i]))
        orc, orc2 = run(idx, true), run(idx, true)
        uni, dev = run(idx, [None] * len(idx)), run(idx, bel)
        for k in range(len(idx)):
            q, vis = orc[k]["q"], orc[k]["visits"]
            best = int(orc[k]["action"])
            hand = true[k][0][0]
            pv = 0.0 if bel[k] is None else float(bel[k][1] @ (bel[k][0][:, VP] > 0))
            row = {"hand": hand.tolist(), "p_vp_dev": pv}
            for name, r in (("orc2", orc2), ("uni", uni), ("dev", dev)):
                act = int(r[k]["action"])
                row[name] = [int(act == best), float(q[best] - q[act]) if vis[act] > 0 else None]
            rows.append(row)
    acts = H.act(jv, obs, mask, greedy=True)[0].astype(np.int32)
    acts[~free] = mask[~free].argmax(1)
    timer.observe(player, acts, np.flatnonzero(~done_g))
    obs, mask, player, done, info = env.step(acts)
    done_g |= done > 0
    print(f"\r{int(done_g.sum())}/{a.games} games, {len(rows)} positions", end="", file=sys.stderr, flush=True)


def summary(rs):
    out = {"n": len(rs)}
    for name in ("orc2", "uni", "dev"):
        agree = np.mean([r[name][0] for r in rs]) if rs else float("nan")
        reg = [r[name][1] for r in rs if r[name][1] is not None]
        out[name] = {"agree": round(float(agree), 3), "regret": round(float(np.mean(reg)) if reg else 0.0, 4)}
    return out


groups = {
    "all": rows,
    "vp only": [r for r in rows if r["hand"][VP] > 0 and r["hand"][MO] == 0],
    "mono only": [r for r in rows if r["hand"][MO] > 0 and r["hand"][VP] == 0],
    "vp+mono": [r for r in rows if r["hand"][MO] > 0 and r["hand"][VP] > 0],
    "neither": [r for r in rows if r["hand"][MO] == 0 and r["hand"][VP] == 0],
}
res = {k: summary(v) for k, v in groups.items()}
print()
print(json.dumps(res, indent=1))
json.dump({"args": vars(a), "summary": res, "rows": rows}, open(a.out, "w"))
