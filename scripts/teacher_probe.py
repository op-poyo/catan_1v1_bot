"""Is high-budget search a useful teacher? Compare our search at several budgets with our plain net, per phase.

jvstokes's net plays both seats (greedy); each game contributes one position per phase (setup, early 1-20,
mid 21-59, late 60+) at a pre-drawn turn. At each sampled position we record our net's top move, our
search's choice at each budget, and jvstokes's net searched at the top budget as an independent reference.

python scripts/teacher_probe.py --games 800 --sims 256,1024,2048
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from catan1v1.core import engine as E
from catan1v1.rl import hexzero as H
from catan1v1.rl.jvsearch import TorchEvaluator, search_config

# isort: split
from catan1v1.core import search as S

PHASES = ("setup", "early", "mid", "late")


def search(pool, ev, env, idx):
    pool.set_roots_venv(env, idx)
    pool.run(ev)
    return [pool.result(j) for j in range(len(idx))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/hex2_u425.pt")
    ap.add_argument("--games", type=int, default=800)
    ap.add_argument("--sims", default="256,1024,2048")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", default="runs/teacher/probe.jsonl")
    a = ap.parse_args()
    sims = [int(s) for s in a.sims.split(",")]
    ours, jv = H.load(a.model).eval(), H._JVNet().eval()
    ev_ours, ev_jv = TorchEvaluator(ours), TorchEvaluator(jv)
    pools = {s: S.SearchPool(a.games, search_config(f"sims={s}")) for s in sims}
    ref = S.SearchPool(a.games, search_config(f"sims={max(sims)}"))
    rng = np.random.default_rng(a.seed)
    n = a.games
    target = np.stack([rng.integers(0, 8, n), rng.integers(1, 21, n), rng.integers(21, 60, n),
                       rng.integers(60, 90, n)], 1)  # fmt: skip
    taken = np.zeros((n, 4), bool)
    setup_count = np.zeros(n, int)
    env = E.VecEnv(n, seed=a.seed, threads=8)
    obs, mask, player = env.reset()
    live = np.ones(n, bool)
    out = open(a.out, "w")
    rows = 0
    while live.any():
        m = mask.astype(bool)
        turn = np.asarray(env.turn)
        free = live & (m.sum(1) >= 2)
        ph = np.where(turn == 0, 0, np.where(turn <= 20, 1, np.where(turn < 60, 2, 3)))
        due = np.where(ph == 0, setup_count >= target[:, 0], turn >= target[np.arange(n), ph])
        pick = np.flatnonzero(free & due & ~taken[np.arange(n), ph])
        if len(pick):
            with torch.no_grad():
                o = torch.from_numpy(obs[pick]).to(H.DEV)
                mm = torch.from_numpy(m[pick]).to(H.DEV)
                lg, v = H.forward(ours, o, mm)
                prior = torch.softmax(lg.float(), -1).cpu().numpy()
                val = v.float().cpu().numpy()
            res = {s: search(pools[s], ev_ours, env, pick) for s in sims}
            rj = search(ref, ev_jv, env, pick)
            for j, g in enumerate(pick):
                legal = np.flatnonzero(m[g])
                rec = {"phase": PHASES[ph[g]], "turn": int(turn[g]), "legal": len(legal),
                       "net_top": int(prior[j].argmax()), "net_p": prior[j][legal].round(4).tolist(),
                       "acts": legal.tolist(), "v": float(val[j]), "jv": int(rj[j]["action"]),
                       "jv_pol": rj[j]["policy"][legal].round(4).tolist()}  # fmt: skip
                for s in sims:
                    r = res[s][j]
                    rec[f"s{s}"] = int(r["action"])
                    rec[f"pol{s}"] = r["policy"][legal].round(4).tolist()
                    rec[f"q{s}"] = r["q"][legal].round(4).tolist()
                    rec[f"n{s}"] = r["visits"][legal].tolist()
                out.write(json.dumps(rec) + "\n")
                rows += 1
            taken[pick, ph[pick]] = True
            out.flush()
        setup_count += (turn == 0) & free
        acts = np.zeros(n, np.int32)
        idx = np.flatnonzero(live)
        acts[idx] = H.act(jv, obs[idx], m[idx], greedy=True)[0]
        obs, mask, player, done, info = env.step(acts)
        live &= ~(done > 0)
    print(f"{rows} positions -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
