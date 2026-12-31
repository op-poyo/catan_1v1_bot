"""Search self-play with playout-cap randomisation (KataGo-style), iterated in rounds.

gen:   every move is chosen by jvstokes's Gumbel search with our net. Most moves use a cheap search (--fast sims);
       with probability --p-full a move gets a full search (--sims) and becomes a training row (q, visits, prior).
       Moves where the cheap search overrode the net's top move also get a full search (--p-disagree).
       Adaptive: moves where the net is already --sure (top-move prob) get a full search only with prob --p-sure
       (their value rows are reweighted to compensate), and above --skip-fast the net's move is played unsearched.
       Hidden-card-critical moves (the opponent's unseen dev cards, if VP cards, would bring them within --crit-gap
       of winning: the VP-card-or-Monopoly spots) always get a full search.
       A fraction of games (--opp-frac) puts an opponent in one seat, drawn by --opp-mix from jvstokes's raw net,
       jvstokes's net with a small search (jvs, --opp-sims), our earlier kept checkpoints (the league) and
       jvstokes's four scripted bots, to stay generally strong.
train: policy towards the prior sharpened by the completed search Q (pi' ~ exp(log p + Q / tau), as jvstokes),
       value towards TD(lambda) over the full searches' root values, ending at the result, with the recorded
       dice/dev-card/steal luck (--luck, Clairo's correction via jvstokes's LuckTracker) taken off along the way.
loop:  gen -> train -> --eval-games check vs jvstokes's raw net, repeated; each round trains on the last --window
       rounds. Keeps the best net (best.pt); a round scoring more than --rollback below the best is discarded and the
       next round starts again from the best. Safe to rerun after a crash: it resumes from state.json, keeping
       finished shards, checkpoints and scores. Every --search-every rounds it also plays --search-games with
       --search-sims search on both sides, the score closest to the full-bot result.
       --student D,BLOCKS first distils --init into a bigger net (hexL: 96,8).

  python -m catan1v1.rl.azloop loop --init models/plus_u4200.pt --dir runs/azk --rounds 6 --games 3072
  python -m catan1v1.rl.azloop loop --init models/plus_u4200.pt --dir runs/azL --student 96,8 --threads 24
  ... --opp-mix jv=0.2,jvs=0.4,league=0.3,bots=0.1   # with --opp-frac 0.25: 10% of games vs jvstokes's 64-sim search
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from ..bots import devbelief as DB
from ..core import engine as E
from ..external.jvstokes import ScriptedBots
from . import hexplus as HP
from . import hexzero as H
from .gpu import DEV
from .jvsearch import ADAPT, TorchEvaluator, search_config, second_settle

# isort: split
from ..core import search as S
from ..core import tools as DI
from ..core import tools as LK

KEYS = ("obs", "mask", "logits", "q", "visits", "root", "decider", "game", "ply", "turn", "w", "dev")
VKEYS = ("v_obs", "v_decider", "v_game", "v_turn", "v_dev")


class SearchOpp:
    """An opponent choosing each move by Gumbel search (--opp-sims) with a net (jvstokes's, for 'jvs')."""

    def __init__(self, net, envs: int, sims: int, threads: int):
        self.ev = TorchEvaluator(net)
        self.pool = S.SearchPool(envs, search_config(f"sims={sims}", threads=threads))

    def act(self, env, idx: np.ndarray, m: np.ndarray, acts: np.ndarray) -> None:
        idx = idx[m[idx].sum(1) >= 2]
        if len(idx):
            self.pool.set_roots_venv(env, idx)
            self.pool.run(self.ev)
            acts[idx] = [self.pool.result(j)["action"] for j in range(len(idx))]


def parse_mix(mix: str) -> dict[str, float]:
    return {k: float(v) for k, v in (x.split("=") for x in mix.split(",") if x)}


def opponents(
    jv, league: list[str], mix: str, jv_search: SearchOpp | None = None, qatan=None
) -> tuple[list, np.ndarray]:
    """[(name, net, scripted-bot id, SearchOpp or QatanSide)] and their sampling weights, from
    --opp-mix 'jv=..,jvs=..,league=..,bots=..,qatan=..'."""
    w = parse_mix(mix)
    if not league:
        w["jv"] = w.get("jv", 0.0) + w.pop("league", 0.0)
    opps, wt = [], []
    for name, share in w.items():
        if share <= 0:
            continue
        group = {"jv": [("jv", jv)], "jvs": [("jvsearch", jv_search)],
                 "league": [(f"league:{os.path.basename(p)}", H.load(p).eval()) for p in league],
                 "bots": [(f"bot:{b}", b) for b in ("greedy", "devrush", "city", "road")],
                 "qatan": [("qatan", qatan)]}[name]  # fmt: skip
        opps += group
        wt += [share / len(group)] * len(group)
    wt = np.asarray(wt, np.float64)
    return opps, wt / wt.sum()


_CRIT = [E.glob_index(k) for k in ("vp_me", "vp_pub_op", "vp_to_win", "dev_hidden_op")]


def qatan_side(spec: str, seed: int = 0):
    """QATAN as an opponent, from --qatan 'preset=v53_fast,search=0,...' (as ``qatanmatch`` takes it)."""
    from .qatanmatch import side

    return side(f"qatan:{spec}", None, 0, 1, seed)


def _is_qatan(o) -> bool:
    return type(o).__name__ == "QatanSide"


def critical(obs: np.ndarray, gap: int) -> np.ndarray:
    """Moves where the opponent's hidden dev cards, if all VP cards, would leave them within ``gap`` of winning."""
    vme, vop, left, hid = np.rint(obs[:, _CRIT].astype(np.float32) * [15, 15, 15, 5]).T
    return (hid > 0) & (vop + hid >= vme + left - gap)


def masked_argmax(net, obs: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad(), torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
        lg = net(torch.from_numpy(obs).to(DEV))[0].float().clamp(-60, 60)
    lg = lg.cpu().numpy()
    return np.where(m, lg, -np.inf).argmax(1), lg


def interval_luck(cl: np.ndarray, total: np.ndarray, game: np.ndarray, ply: np.ndarray) -> np.ndarray:
    """Luck between each row and its game's next row (or the game's end), from cumulative luck at each row."""
    out = np.empty(len(cl))
    order = np.lexsort((ply, game))
    g, c = game[order], cl[order]
    nxt = np.r_[c[1:], 0.0]
    last = np.r_[g[1:] != g[:-1], True]
    nxt[last] = total[g[last]]
    out[order] = nxt - c
    return out


def gen_shard(
    net,
    opps,
    opp_w,
    fast,
    full,
    ev,
    n: int,
    seed: int,
    p_full: float,
    opp_frac: float,
    p_disagree: float = 1.0,
    threads: int = 8,
    sure: float = 1.0,
    p_sure: float | None = None,
    skip_fast: float = 1.0,
    crit_gap: int = -1,
    p_value: float = 0.0,
    luck: bool = False,
    adapt: bool = False,
    dev_belief: bool = False,
    settle2_plain: bool = False,
    record_qatan: bool = False,
    qatan_both: float = 0.0,
) -> tuple[dict, dict]:
    """Full searches go to a random --p-full of moves plus, with prob --p-disagree, every move where the cheap
    search picked something other than the net's top move (the positions the net has most to learn from).
    Moves whose net top-move prob is >= ``sure`` get a full search with prob ``p_sure`` instead (59% of full
    searches, but 5% of the policy signal, at 0.99); >= ``skip_fast`` plays the net's top move without the cheap
    search. Hidden-card-critical moves (``critical``, unless ``crit_gap`` < 0) always get one.
    Row weight ``w`` (--p-full / chance of a full search) lets training keep the value targets unbiased.
    A random ``p_value`` of the other moves are kept as value-only rows (``v_*``: position and game result).
    ``luck``: at every dice roll, dev-card draw and steal, the net values each outcome; the realised outcome's gain
    over their probability-weighted mean is that event's luck (seat 0's view). ``luck`` per row is the luck until
    the game's next row, ``v_luck`` per value row the luck until the end; training takes it off the value targets.
    ``adapt``: ``full`` is one pool per ``jvsearch.ADAPT`` tier, and each full search gets its tier's share of the
    sims by the net's top-move prob (more on unsure moves, fewer on near-certain ones).
    ``dev_belief``: searches sample the opponent's hidden dev cards from card timing (``bots.devbelief``).
    ``settle2_plain``: second settlements take the net's top move, unsearched and unrecorded (search picks worse
    ones there: 54.0% per board pair for the net's move vs 256-sim search's).
    ``record_qatan``: QATAN's own moves become teacher rows (``teach`` = 1; its move in ``visits``, its critic's
    value as ``root``); ``qatan_both``: share of QATAN games where it plays both seats."""
    rng = np.random.default_rng(seed)
    q_ids = [k for k, (_, o) in enumerate(opps) if _is_qatan(o)]
    cfg = E.Config(auto_forced=0) if luck or q_ids else None  # QATAN's mirror must see every move
    env = E.VecEnv(n, seed=seed, threads=threads, config=cfg, priv=True)
    tracker = LK.LuckTracker(ev, env) if luck else None
    timer = DB.VecDevTimer(n) if dev_belief and DB.HAS_DEV_BELIEF else None
    fulls = list(full) if adapt else [full]
    cuts = [c for c, _ in ADAPT][1:]

    def search(pool, idx):
        if timer is not None:
            for j, i in enumerate(idx):
                DB.set_dev_belief(pool, j, timer.belief(i, int(player[i]), obs[i]))
        pool.set_roots_venv(env, idx)
        pool.run(ev)
        return [pool.result(j) for j in range(len(idx))], [pool.stats(j)["root_search_value"] for j in range(len(idx))]

    cl, total = np.zeros(n), np.zeros(n)
    obs, mask, player = env.reset()
    has_opp = rng.random(n) < opp_frac
    opp_seat = np.where(has_opp, rng.integers(0, 2, n), -1)
    opp_id = np.where(has_opp, rng.choice(len(opps), n, p=opp_w), -1)
    if qatan_both > 0:
        opp_seat[np.isin(opp_id, q_ids) & (rng.random(n) < qatan_both)] = 2  # QATAN in both seats
    qg, mirrors = np.flatnonzero(np.isin(opp_id, q_ids)), [None] * n
    if len(qg):
        # QATAN's games get their ports moved to cppanatron's fixed slots, and a mirror in its simulator
        from ..external import qatan as Q

        boards = [Q.layout(E.decode_state(st)) for st in env.get_flat_states(qg)]
        env.set_states(qg, np.stack([E.encode_state(b[0]) for b in boards]),
                       rng.integers(1, 2**63, len(qg), dtype=np.uint64))  # fmt: skip
        for i, (_, land, ports) in zip(qg, boards):
            mirrors[i] = Q.Mirror(land, ports, seed=seed + int(i))
        for k in q_ids:
            opps[k][1].mirrors, opps[k][1].capped = mirrors, set()
    live, winner, ply = np.ones(n, bool), np.full(n, -1), np.zeros(n, np.int32)
    finals = np.zeros((n, E.FINAL_DIM), np.int32)
    rec = {k: [] for k in KEYS + ("upgraded", "cl", "teach") + VKEYS + ("v_cl",)}
    n_moves = n_full = n_dis = n_up = n_skip = n_crit = n_s2 = n_teach = 0
    bots = None
    while live.any():
        m = mask.astype(bool)
        acts = m.argmax(1).astype(np.int32)
        by_opp = live & ((player == opp_seat) | (opp_seat == 2)) & (m.sum(1) >= 2)
        for k in np.unique(opp_id[by_opp]):
            idx = np.flatnonzero(by_opp & (opp_id == k))
            o = opps[k][1]
            if isinstance(o, SearchOpp):
                o.act(env, idx, m, acts)
            elif _is_qatan(o):
                o.player = player
                acts[idx] = o(env, obs, mask, idx)
                ok = idx[o.last_ok] if record_qatan else idx[:0]
                if len(ok):
                    _, lg = masked_argmax(net, obs[ok], m[ok])
                    vis = np.zeros((len(ok), m.shape[1]), np.int32)
                    vis[np.arange(len(ok)), acts[ok]] = 1
                    rec["obs"].append(obs[ok].astype(np.float16))
                    rec["mask"].append(m[ok])
                    rec["logits"].append(lg.astype(np.float16))
                    rec["q"].append(np.zeros((len(ok), m.shape[1]), np.float16))
                    rec["visits"].append(vis)
                    rec["root"].append(np.nan_to_num(o.values(ok)).astype(np.float32))
                    rec["decider"].append(player[ok].astype(np.int8))
                    rec["game"].append(ok.astype(np.int32))
                    rec["ply"].append(ply[ok].copy())
                    rec["turn"].append(np.asarray(env.turn)[ok].astype(np.int16))
                    rec["dev"].append(HP.opp_dev_class(env.priv[ok]).astype(np.int8))
                    rec["upgraded"].append(np.zeros(len(ok), np.int8))
                    rec["w"].append(np.ones(len(ok), np.float32))
                    rec["cl"].append(cl[ok].copy())
                    rec["teach"].append(np.ones(len(ok), np.int8))
                    n_teach += len(ok)
            elif isinstance(o, str):  # one of jvstokes's scripted bots, run by his engine
                bots = bots or ScriptedBots()
                acts[idx] = bots.actions(env.get_flat_states(idx), o)
            else:
                acts[idx] = H.act(o, obs[idx], m[idx], greedy=True)[0]
        for k in q_ids:
            for i in opps[k][1].capped:
                if live[i]:  # past QATAN's 400-turn limit: a draw under its rules
                    live[i], by_opp[i], finals[i] = False, False, env.final[i]
        free = live & ~by_opp & (m.sum(1) >= 2)
        upgraded = np.zeros(n, bool)
        fi = np.flatnonzero(free)
        top, pmax = np.full(n, -1), np.zeros(n, np.float32)
        if len(fi):
            top[fi], lg_free = masked_argmax(net, obs[fi], m[fi])
            logits = np.zeros((n, lg_free.shape[1]), np.float32)
            logits[fi] = lg_free
            lf = np.where(m[fi], lg_free, -np.inf)
            pmax[fi] = 1.0 / np.exp(lf - lf.max(1, keepdims=True)).sum(1)
        pf = np.where(pmax >= sure, p_full if p_sure is None else p_sure, p_full)
        if crit_gap >= 0:
            crit = free & critical(obs, crit_gap)
            pf[crit] = 1.0
            n_crit += int(crit.sum())
        s2 = np.zeros(n, bool)
        if settle2_plain and len(fi):
            s2[fi] = second_settle(env, fi)
            pf[s2] = 0.0
            n_s2 += int(s2.sum())
        is_full = free & (rng.random(n) < pf)
        w = p_full / np.maximum(pf, 1e-9)
        skip = free & ~is_full & ((pmax >= skip_fast) | s2)
        acts[skip] = top[skip]
        n_skip += int(skip.sum())
        idx = np.flatnonzero(free & ~is_full & ~skip)
        if len(idx):
            acts[idx] = [r["action"] for r in search(fast, idx)[0]]
            dis = idx[acts[idx] != top[idx]]
            n_dis += len(dis)
            up = dis[rng.random(len(dis)) < p_disagree]
            upgraded[up], is_full[up] = True, True
            w[up] = 1.0
            n_up += len(up)
        idx = np.flatnonzero(is_full)
        if len(idx):
            tier = np.searchsorted(cuts, pmax[idx], side="right") if adapt else np.zeros(len(idx), int)
            res, roots = [None] * len(idx), np.zeros(len(idx), np.float32)
            for t, pool in enumerate(fulls):
                k = np.flatnonzero(tier == t)
                if len(k):
                    r, v = search(pool, idx[k])
                    for j, x in zip(k, r):
                        res[j] = x
                    roots[k] = v
            acts[idx] = [r["action"] for r in res]
            rec["obs"].append(obs[idx].astype(np.float16))
            rec["mask"].append(m[idx])
            rec["logits"].append(logits[idx].astype(np.float16))
            rec["q"].append(np.stack([r["q"] for r in res]).astype(np.float16))
            rec["visits"].append(np.stack([r["visits"] for r in res]).astype(np.int32))
            rec["root"].append(roots)
            rec["decider"].append(player[idx].astype(np.int8))
            rec["game"].append(idx.astype(np.int32))
            rec["ply"].append(ply[idx].copy())
            rec["turn"].append(np.asarray(env.turn)[idx].astype(np.int16))
            rec["dev"].append(HP.opp_dev_class(env.priv[idx]).astype(np.int8))
            rec["upgraded"].append(upgraded[idx].astype(np.int8))
            rec["w"].append(w[idx].astype(np.float32))
            rec["cl"].append(cl[idx].copy())
            rec["teach"].append(np.zeros(len(idx), np.int8))
        if p_value > 0:
            vi = np.flatnonzero(free & ~is_full & (rng.random(n) < p_value))
            rec["v_obs"].append(obs[vi].astype(np.float16))
            rec["v_decider"].append(player[vi].astype(np.int8))
            rec["v_game"].append(vi.astype(np.int32))
            rec["v_turn"].append(np.asarray(env.turn)[vi].astype(np.int16))
            rec["v_dev"].append(HP.opp_dev_class(env.priv[vi]).astype(np.int8))
            rec["v_cl"].append(cl[vi].copy())
        n_moves += int(free.sum())
        n_full += int(is_full.sum())
        if timer is not None:
            timer.observe(player, acts, np.flatnonzero(live))
        if tracker is not None:
            tracker.before(acts, np.flatnonzero(live))
        ql = qg[live[qg]]
        mover = player.copy()
        pre = {int(i): env.get_state(int(i)) for i in ql if E.A_ROBBER <= acts[i] <= E.A_BUYDEV}
        obs, mask, player, done, info = env.step(acts)
        for i in ql[done[ql] == 0]:
            mirrors[i].apply(int(acts[i]), int(mover[i]), pre.get(int(i)), env.get_state(int(i)))
        if tracker is not None:
            cl += np.where(live, tracker.after(done), 0.0)
        ply[live] += 1
        fin = np.flatnonzero((done > 0) & live)
        winner[fin] = info[fin, 0]
        finals[fin] = env.final[fin]
        total[fin] = cl[fin]
        live[fin] = False
    env.close()
    out = {k: np.concatenate(v) for k, v in rec.items() if v}
    for pre in ("", "v_"):
        if pre + "game" in out:
            w, dec = winner[out[pre + "game"]], out[pre + "decider"]
            out[pre + "z"] = np.where(w == dec, 1.0, np.where(w == 1 - dec, -1.0, 0.0)).astype(np.float32)
    out["opp"] = opp_id[out["game"]].astype(np.int8)
    out["finals"] = finals
    cl_rows = out.pop("cl")
    v_cl = out.pop("v_cl", None)
    if luck:
        out["luck"] = interval_luck(cl_rows, total, out["game"], out["ply"]).astype(np.float32)
        if v_cl is not None:
            out["v_luck"] = (total[out["v_game"]] - v_cl).astype(np.float32)
    vs = {}
    for k, (name, _) in enumerate(opps):
        g = np.flatnonzero((opp_id == k) & (winner >= 0) & (opp_seat < 2))
        if len(g):
            vs[name] = [len(g), round(float(np.mean(winner[g] != opp_seat[g])), 3)]
    if q_ids:
        vs["qatan_bridge"] = dict(opps[q_ids[0]][1].stats)
        opps[q_ids[0]][1].stats.clear()
    info_d = {"games": n, "moves": n_moves, "full": n_full, "disagree": n_dis, "upgraded": n_up,
              "skipped": n_skip, "critical": n_crit, "rows": len(out["z"]), "value_rows": len(out.get("v_z", ())),
              "settle2_plain": n_s2, "teacher_rows": n_teach,
              "luck": tracker.summary() if tracker is not None else None,
              "vs": vs}  # fmt: skip
    return out, info_d


def gen(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    net, jv = H.load(a.model).eval(), H._JVNet().eval()
    jv_search = SearchOpp(jv, a.envs, a.opp_sims, a.threads) if parse_mix(a.opp_mix).get("jvs", 0) > 0 else None
    qatan = qatan_side(a.qatan, a.seed) if parse_mix(a.opp_mix).get("qatan", 0) > 0 else None
    opps, opp_w = opponents(jv, [p for p in a.league.split(",") if p], a.opp_mix, jv_search, qatan)
    ev = TorchEvaluator(net)
    fast = S.SearchPool(a.envs, search_config(f"sims={a.fast}", threads=a.threads))
    if a.adapt:
        full = [S.SearchPool(a.envs, search_config(f"sims={max(8, int(a.sims * m))},{a.full_cfg}", threads=a.threads))
                for _, m in ADAPT]  # fmt: skip
    else:
        full = S.SearchPool(a.envs, search_config(f"sims={a.sims},{a.full_cfg}", threads=a.threads))
    k = len(glob.glob(os.path.join(a.out, "shard_*.npz")))
    while k * a.envs < a.games:
        t0 = time.time()
        d, info = gen_shard(net, opps, opp_w, fast, full, ev, a.envs, a.seed + 1000 * k, a.p_full, a.opp_frac,
                            a.p_disagree, a.threads, a.sure, a.p_sure, a.skip_fast, a.crit_gap, a.p_value,
                            bool(a.luck), bool(a.adapt), bool(a.dev_belief), a.settle2 == "plain",
                            bool(a.record_qatan), a.qatan_both)  # fmt: skip
        p = os.path.join(a.out, f"shard_{k:03d}")
        np.savez_compressed(p + ".tmp.npz", **d)
        os.replace(p + ".tmp.npz", p + ".npz")
        info["secs"] = round(time.time() - t0)
        with open(p + ".json", "w") as f:
            json.dump(info, f)
        print(f"shard {k}: {info}", flush=True)
        k += 1


AUX = ("a_vp", "a_turns", "a_node", "a_edge", "a_dev", "a_w")


def aux_targets(d: dict, pre: str = "") -> dict:
    """Extra-head targets (``hexplus.aux_loss``) for a shard's rows: final VP margin, turns left, final owner of
    every corner and road, the opponent's dev cards at the time. Shards from before ``finals`` get weight 0."""
    n = len(d[pre + "decider"])
    if "finals" not in d or pre + "dev" not in d:
        z = np.zeros(n, np.int8)
        return {pre + "a_vp": z, pre + "a_turns": z, pre + "a_node": np.zeros((n, E.NUM_NODES), np.int8),
                pre + "a_edge": np.zeros((n, E.NUM_EDGES), np.int8), pre + "a_dev": np.zeros((n, HP.N_DEV), np.int8),
                pre + "a_w": np.zeros(n, np.float32)}  # fmt: skip
    tg = E.final_targets(d["finals"][d[pre + "game"]], d[pre + "decider"], d[pre + "turn"].astype(np.int64))
    return {pre + "a_vp": (tg["vp_margin"] + 15).astype(np.int8),
            pre + "a_turns": HP.turns_left_class(tg["turns_left"]).astype(np.int8),
            pre + "a_node": tg["node"].astype(np.int8), pre + "a_edge": tg["edge"].astype(np.int8),
            pre + "a_dev": d[pre + "dev"].astype(np.int8), pre + "a_w": np.ones(n, np.float32)}  # fmt: skip


def load_rows(dirs: list[str], lam: float, tau: float, luck_coef: float = 1.0) -> dict:
    parts = []
    for dr in dirs:
        for p in sorted(glob.glob(os.path.join(dr, "shard_*.npz"))):
            d = dict(np.load(p))
            d.update(aux_targets(d))
            if "v_z" in d:
                d.update(aux_targets(d, "v_"))
            d.pop("finals", None)
            d.setdefault("w", np.ones(len(d["z"]), np.float32))
            d.setdefault("luck", np.zeros(len(d["z"]), np.float32))
            d.setdefault("teach", np.zeros(len(d["z"]), np.int8))
            if "v_z" in d:
                vl = d.pop("v_luck", np.zeros(len(d["v_z"]), np.float32))
                sgn = np.where(d["v_decider"] == 0, 1.0, -1.0)
                d["v_z"] = np.clip(d["v_z"] - luck_coef * sgn * vl, -1.0, 1.0).astype(np.float32)
            off = (len(parts) + 1) * 1_000_000
            d["game"] = d["game"].astype(np.int64) + off
            if "v_game" in d:
                d["v_game"] = d["v_game"].astype(np.int64) + off
            parts.append(d)
    keys = set.intersection(*(set(x) for x in parts)) - {k for k in parts[0] if k.startswith("v_")}
    d = {k: np.concatenate([x[k] for x in parts]) for k in keys}
    vp = [x for x in parts if "v_z" in x]
    if vp:
        d.update({k: np.concatenate([x[k] for x in vp]) for k in ("v_obs", "v_z", "v_game", *("v_" + a for a in AUX))})
    m = d["mask"]
    qc = DI.completed_q(d["q"].astype(np.float64), d["visits"], d["logits"].astype(np.float32), m, d["root"])
    pi = DI.soft_targets(d["logits"].astype(np.float32), qc, m, tau)
    t = np.flatnonzero(d["teach"] == 1)
    if len(t):  # a teacher's move: one-hot, smoothed over the legal moves
        legal = m[t].astype(np.float64)
        pi[t] = 0.05 * legal / legal.sum(1, keepdims=True)
        pi[t, d["visits"][t].argmax(1)] += 0.95
    d["pi"] = pi.astype(np.float16)
    g = LK.lambda_returns(d["root"], d["z"], d["decider"], d["game"], d["ply"], lam, luck=luck_coef * d["luck"])
    d["g"] = np.clip(g, -1.0, 1.0).astype(np.float32)
    return d


def train(a) -> None:
    d = load_rows(a.data, a.lam, a.tau, a.luck_coef)
    gk = d["game"]
    hold = (gk % 20) == 0
    aux = a.aux > 0
    net = H.load(a.model, aux=aux)
    obs, mask = torch.from_numpy(d["obs"]), torch.from_numpy(d["mask"])
    tg = {k: torch.from_numpy(d[k]) for k in AUX} if aux else {}
    vtg = {k: torch.from_numpy(d["v_" + k]) for k in AUX if "v_" + k in d} if aux else {}
    pi, g = torch.from_numpy(d["pi"]), torch.from_numpy(d["g"])
    vw = torch.from_numpy((d["w"] / d["w"].mean()).astype(np.float32))
    tr, ho = np.flatnonzero(~hold), np.flatnonzero(hold)
    use_v = a.vrow_coef > 0 and "v_z" in d
    if use_v:
        vobs, vz = torch.from_numpy(d["v_obs"]), torch.from_numpy(d["v_z"])
        vhold = (d["v_game"] % 20) == 0
        vtr, vho = np.flatnonzero(~vhold), np.flatnonzero(vhold)

    def holdout() -> str:
        net.eval()
        agree = ce = vl = 0.0
        with torch.no_grad():
            for b in range(0, len(ho), 4096):
                j = torch.from_numpy(ho[b : b + 4096])
                lg, v = H.forward(net, obs[j].to(DEV).float(), mask[j].to(DEV))
                t = pi[j].to(DEV).float()
                agree += (lg.argmax(-1) == t.argmax(-1)).float().sum().item()
                ce += -(t * torch.log_softmax(lg, -1).clamp(min=-30)).sum().item()
                vl += ((v - g[j].to(DEV)) ** 2).sum().item()
            vr = 0.0
            if use_v:
                for b in range(0, len(vho), 4096):
                    j = torch.from_numpy(vho[b : b + 4096])
                    with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                        v = net(vobs[j].to(DEV).float())[1].float()
                    vr += ((v - vz[j].to(DEV)) ** 2).sum().item()
        net.train()
        extra = f" result-se {vr / max(1, len(vho)):.4f} ({len(vho)} value-only rows)" if use_v else ""
        return f"agree {agree / len(ho):.3f} ce {ce / len(ho):.4f} vse {vl / len(ho):.4f}{extra}"

    print(f"train {len(tr)} rows, holdout {len(ho)}; before {holdout()}", flush=True)
    head = [p for n, p in net.named_parameters() if n.split(".")[0] in ("o_aux", "o_node_aux", "o_edge_aux")]
    rest = [p for n, p in net.named_parameters() if n.split(".")[0] not in ("o_aux", "o_node_aux", "o_edge_aux")]
    groups = [{"params": rest}] + ([{"params": head, "lr": a.aux_lr or a.lr}] if head else [])
    opt = torch.optim.Adam(groups, lr=a.lr, eps=1e-5)
    scaler = torch.amp.GradScaler(DEV.type, enabled=DEV.type == "cuda")
    rng = np.random.default_rng(a.seed)
    steps, s, tot, since = int(a.epochs * len(tr) / a.batch), 0, np.zeros(3), 0

    def heads(o, m, t_aux):
        """(masked logits, value, extra-head loss): the extra heads only on rows with targets (``a_w`` > 0)."""
        if not aux or not t_aux:
            if m is None:
                with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
                    lg, v = net(o)[:2]
                return lg.float(), v.float(), torch.zeros((), device=DEV)
            return (*H.forward(net, o, m), torch.zeros((), device=DEV))
        with torch.autocast(DEV.type, dtype=torch.float16, enabled=DEV.type == "cuda"):
            lg, v, out = net(o, aux=True)
        k = t_aux["a_w"] > 0
        al = torch.zeros((), device=DEV)
        if k.any():
            names = {"vp": "a_vp", "turns": "a_turns", "node": "a_node", "edge": "a_edge", "dev": "a_dev"}
            t = {n: t_aux[x][k].to(DEV).long() for n, x in names.items()}
            t["w"] = t_aux["a_w"][k].to(DEV)
            al = HP.aux_loss({n: x[k.to(DEV)] for n, x in out.items()}, t)
        lg = lg.float() if m is None else lg.float().masked_fill(~m, -1e9)
        return lg, v.float(), al

    net.train()
    while s < steps:
        perm = rng.permutation(tr)
        for b0 in range(0, len(perm) - a.batch + 1, a.batch):
            if s >= steps:
                break
            j = torch.from_numpy(perm[b0 : b0 + a.batch])
            o, m, t, z = obs[j].to(DEV).float(), mask[j].to(DEV), pi[j].to(DEV).float(), g[j].to(DEV)
            wv = vw[j].to(DEV)
            for pg in opt.param_groups:
                pg["lr"] = a.lr * min(1.0, (s + 1) / 200)
            lg, v, al = heads(o, m, {k: x[j] for k, x in tg.items()})
            pl = -(t * torch.log_softmax(lg, -1).clamp(min=-30)).sum(-1).mean()
            vl = (wv * (v - z) ** 2).sum() / wv.sum()
            loss = pl + a.value_coef * vl + a.aux * al
            if use_v:
                jv = torch.from_numpy(rng.choice(vtr, a.batch))
                _, vv, val = heads(vobs[jv].to(DEV).float(), None, {k: x[jv] for k, x in vtg.items()} if vtg else {})
                loss = loss + a.vrow_coef * ((vv - vz[jv].to(DEV)) ** 2).mean() + a.aux * val
                al = al + val
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += [pl.item(), vl.item(), al.item() / (2 if use_v else 1)]
            s, since = s + 1, since + 1
            if s % 1000 == 0 or s == steps:
                m = tot / since
                print(f"step {s}/{steps} pol {m[0]:.4f} val {m[1]:.4f} aux {m[2]:.4f}", flush=True)
                tot[:], since = 0, 0
    print(f"after {holdout()}", flush=True)
    net.eval()
    H.save(net, a.out, {"azloop": {k: v for k, v in vars(a).items() if k != "func"}})


def run(cmd: list[str], log: str) -> None:
    with open(log, "a") as f:
        f.write(f"$ {' '.join(cmd)}\n")
        f.flush()
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)


def evaluate(a) -> None:
    """Raw net vs jvstokes's raw net, or with --search N both sides searching N sims (closer to the full bot)."""
    net = H.load(a.model).eval().to(DEV)
    if a.search:
        from .jvsearch import make_player, match, search_player

        ours = search_player(net, a.games, f"sims={a.search}", a.threads)
        theirs = make_player(f"jvsearch:sims={a.search}", None, a.games, a.threads)
        r = match(ours, theirs, a.games, a.seed, threads=a.threads)
    else:
        r = H.evaluate(net, "jv", a.games, a.seed, H._JVNet().eval(), threads=a.threads)
    r = {k: int(v) if k in ("n", "draws", "secs") else float(v) for k, v in r.items()}
    print(a.model, f"vs jv{f' (both {a.search}-sim search)' if a.search else ''}", H.fmt(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f)


def loop(a) -> None:
    os.makedirs(a.dir, exist_ok=True)
    py = [sys.executable, "-m", "catan1v1.rl.azloop"]
    log = os.path.join(a.dir, "loop.log")
    sp = os.path.join(a.dir, "state.json")
    st = json.load(open(sp)) if os.path.exists(sp) else {"rounds": {}}

    def save_state():
        with open(sp + ".tmp", "w") as f:
            json.dump(st, f, indent=1)
        os.replace(sp + ".tmp", sp)

    def score(model: str, tag: str, search: int = 0) -> float:
        out = os.path.join(a.dir, f"eval_{'s' if search else ''}{tag}.json")
        if not os.path.exists(out):
            games = a.search_games if search else a.eval_games
            run(py + ["eval", "--model", model, "--games", str(games), "--threads", str(a.threads),
                      "--search", str(search), "--out", out], log)  # fmt: skip
        return json.load(open(out))["rate"]

    def qscore(model: str, tag: str) -> float:
        out = os.path.join(a.dir, f"eval_q{tag}.json")
        if not os.path.exists(out):
            run(py[:-1] + ["catan1v1.rl.qatanmatch", "--model", model, "--a", a.qatan_a, "--b", f"qatan:{a.qatan_b}",
                           "--pairs", str(a.qatan_pairs), "--threads", str(a.threads), "--seed", "71",
                           "--out", out], log)  # fmt: skip
        return json.load(open(out))["rate"]

    init = a.init
    if a.student:
        d, blocks = map(int, a.student.split(","))
        init = os.path.join(a.dir, "student.pt")
        if not os.path.exists(init):
            ck = torch.load(a.init, map_location="cpu", weights_only=False)["cfg"]
            attn = ",".join(map(str, ck.get("attn") or ()))
            run([sys.executable, "-m", "catan1v1.rl.hexzero", "bc", "--teacher", a.init, "--d", str(d),
                 "--blocks", str(blocks), "--attn", attn, "--out", os.path.join(a.dir, "student_bc.pt"),
                 "--hours", "100", "--updates", str(a.distill_updates), "--eval-every", "1000000",
                 "--threads", str(a.threads), "--log", os.path.join(a.dir, "student_bc.log")], log)  # fmt: skip
            os.replace(os.path.join(a.dir, "student_bc.pt"), init)
    if "best" not in st:
        st.update(best=init, best_rate=score(init, "r0"), cur=init)
        save_state()
        print(f"start {init}: {100 * st['best_rate']:.1f}% vs jv", flush=True)
    if a.search_every and "search0" not in st:
        st["search0"] = score(init, "r0", a.search_sims)
        save_state()
        print(f"start {init}: {100 * st['search0']:.1f}% vs jv, both {a.search_sims}-sim search", flush=True)
    if a.qatan_pairs and "qatan0" not in st:
        st["qatan0"] = qscore(init, "r0")
        save_state()
        print(f"start {init}: {100 * st['qatan0']:.1f}% per pair vs qatan:{a.qatan_b} ({a.qatan_a})", flush=True)
    for r in range(1, a.rounds + 1):
        key = str(r)
        if key in st["rounds"]:
            continue
        cur, out = st["cur"], os.path.join(a.dir, f"r{r}.pt")
        data = os.path.join(a.dir, f"r{r}")
        past = [init] + [os.path.join(a.dir, f"r{i}.pt") for i in range(1, r) if st["rounds"][str(i)]["kept"]]
        league = [x for x in past if x != cur][-a.league_size :] if a.league_size else []
        run(py + ["gen", "--model", cur, "--out", data, "--games", str(a.games), "--envs", str(a.envs),
                  "--sims", str(a.sims), "--fast", str(a.fast), "--p-full", str(a.p_full),
                  "--opp-frac", str(a.opp_frac), "--opp-mix", a.opp_mix, "--opp-sims", str(a.opp_sims),
                  "--qatan", a.qatan, "--record-qatan", str(a.record_qatan), "--qatan-both", str(a.qatan_both),
                  "--league", ",".join(league),
                  "--p-disagree", str(a.p_disagree), "--seed", str(1000003 * r),
                  "--sure", str(a.sure), "--p-sure", str(a.p_sure), "--skip-fast", str(a.skip_fast),
                  "--crit-gap", str(a.crit_gap), "--p-value", str(a.p_value), "--luck", str(a.luck),
                  "--adapt", str(a.adapt), "--dev-belief", str(a.dev_belief),
                  "--settle2", a.settle2, "--full-cfg", a.full_cfg,
                  "--threads", str(a.threads)], log)  # fmt: skip
        if not os.path.exists(out):
            dirs = [os.path.join(a.dir, f"r{i}") for i in range(max(1, r - a.window + 1), r + 1)]
            run(py + ["train", "--model", cur, "--out", out + ".part", "--lr", str(a.lr), "--epochs", str(a.epochs),
                      "--tau", str(a.tau), "--lam", str(a.lam), "--value-coef", str(a.value_coef),
                      "--vrow-coef", str(a.vrow_coef), "--luck-coef", str(a.luck_coef), "--aux", str(a.aux),
                      "--aux-lr", str(a.aux_lr),
                      "--data", *dirs], log)  # fmt: skip
            os.replace(out + ".part", out)
        if a.keep_data:
            for i in range(1, r - max(a.keep_data, a.window) + 1):
                shutil.rmtree(os.path.join(a.dir, f"r{i}"), ignore_errors=True)
        rate = score(out, f"r{r}")
        kept = rate >= st["best_rate"] - a.rollback
        if rate > st["best_rate"]:
            shutil.copyfile(out, os.path.join(a.dir, "best.pt"))
            st.update(best=os.path.join(a.dir, "best.pt"), best_rate=rate, best_round=r)
        st["cur"] = out if kept else st["best"]
        st["rounds"][key] = {"rate": rate, "kept": kept, "trained_from": cur}
        srate = ""
        if a.search_every and r % a.search_every == 0:
            st["rounds"][key]["search_rate"] = score(out, f"r{r}", a.search_sims)
            srate = f"; {100 * st['rounds'][key]['search_rate']:.1f}% with {a.search_sims}-sim search on both sides"
        if a.qatan_pairs and a.qatan_every and r % a.qatan_every == 0:
            st["rounds"][key]["qatan_rate"] = qscore(out, f"r{r}")
            srate += f"; {100 * st['rounds'][key]['qatan_rate']:.1f}% per pair vs qatan:{a.qatan_b}"
        save_state()
        print(f"round {r}: {100 * rate:.1f}% vs jv, best {100 * st['best_rate']:.1f}%"
              f"{'' if kept else ' (rolled back)'}{srate}", flush=True)  # fmt: skip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m catan1v1.rl.azloop")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def gen_args(p, model=True):
        if model:
            p.add_argument("--model", required=True)
        p.add_argument("--games", type=int, default=3072)
        p.add_argument("--envs", type=int, default=512)
        p.add_argument("--sims", type=int, default=512, help="full search")
        p.add_argument("--fast", type=int, default=64, help="cheap search for unrecorded moves")
        p.add_argument("--p-full", type=float, default=0.4, help="full-search chance, unsure moves")
        p.add_argument("--opp-frac", type=float, default=0.25, help="games with an opponent from --opp-mix in one seat")
        p.add_argument(
            "--opp-mix",
            default="jv=0.4,league=0.4,bots=0.2",
            help="opponent shares: jvstokes's raw net (jv), jvstokes's net with --opp-sims search (jvs), "
            "our earlier checkpoints (league), jvstokes's scripted bots (bots), QATAN (qatan, see --qatan)",
        )
        p.add_argument("--qatan", default="preset=v53_fast,search=0", help="the qatan opponent, as qatanmatch takes it")
        p.add_argument("--opp-sims", type=int, default=64, help="search size of the jvs opponent")
        p.add_argument("--record-qatan", type=int, default=0, help="1: QATAN's moves become teacher rows")
        p.add_argument("--qatan-both", type=float, default=0.0, help="share of QATAN games with QATAN in both seats")
        p.add_argument(
            "--p-disagree",
            type=float,
            default=1.0,
            help="chance of a full search where the cheap search overrode the net's top move",
        )
        p.add_argument("--threads", type=int, default=8, help="game-engine and search threads")
        p.add_argument("--sure", type=float, default=0.99, help="net top-move prob from which --p-sure applies")
        p.add_argument("--p-sure", type=float, default=0.05, help="chance of a full search on a --sure move")
        p.add_argument("--skip-fast", type=float, default=0.999, help="play the net's move unsearched from this prob")
        p.add_argument("--crit-gap", type=int, default=1, help="hidden-card-critical moves get a full search; -1: off")
        p.add_argument("--p-value", type=float, default=0.0, help="keep this share of other moves as value-only rows")
        p.add_argument("--luck", type=int, default=1, help="record dice/dev/steal luck for the value targets (0: off)")
        p.add_argument("--adapt", type=int, default=1, help="full-search sims by the net's confidence (jvsearch.ADAPT)")
        p.add_argument("--dev-belief", type=int, default=1, help="searches sample hidden dev cards from card timing")
        p.add_argument(
            "--settle2",
            choices=("search", "plain"),
            default="search",
            help="plain: second settlements take the net's top move, unsearched and not trained on",
        )
        p.add_argument("--full-cfg", default="", help="extra full-search settings, e.g. gumbel_m=32")

    g = sub.add_parser("gen")
    gen_args(g)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--league", default="", help="comma-separated earlier checkpoints to play against")
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--data", nargs="+", required=True)
    t.add_argument("--out", required=True)
    l_ = sub.add_parser("loop")
    l_.add_argument("--init", required=True)
    l_.add_argument("--dir", required=True)
    l_.add_argument("--rounds", type=int, default=6)
    l_.add_argument("--window", type=int, default=4, help="train on the data of the last N rounds")
    l_.add_argument("--keep-data", type=int, default=0, help="delete game data older than N rounds (0: keep all)")
    l_.add_argument("--league-size", type=int, default=4, help="earlier kept checkpoints used as opponents")
    l_.add_argument("--search-sims", type=int, default=256)
    l_.add_argument("--search-every", type=int, default=2, help="every N rounds also score with search on both sides")
    l_.add_argument("--search-games", type=int, default=1000)
    l_.add_argument("--qatan-pairs", type=int, default=0, help="board pairs of each round's QATAN check (0: off)")
    l_.add_argument("--qatan-every", type=int, default=1, help="QATAN check every N rounds")
    l_.add_argument("--qatan-a", default="plain", help="our side in the QATAN check")
    l_.add_argument("--qatan-b", default="preset=v53_fast,search=0,opening=0", help="QATAN in the check")
    gen_args(l_, model=False)
    l_.add_argument("--eval-games", type=int, default=2000)
    l_.add_argument("--rollback", type=float, default=0.03, help="discard a round scoring this far below the best")
    l_.add_argument("--student", default="", help="D,BLOCKS: first distil --init into a bigger net (hexL: 96,8)")
    l_.add_argument("--distill-updates", type=int, default=150, help="distillation updates (~65k positions each)")
    v = sub.add_parser("eval")
    v.add_argument("--model", required=True)
    v.add_argument("--games", type=int, default=2000)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--threads", type=int, default=8)
    v.add_argument("--search", type=int, default=0, help="both sides search this many sims")
    v.add_argument("--out", default="")
    for p in (t, l_):
        p.add_argument("--epochs", type=float, default=2.0)
        p.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--batch", type=int, default=512)
    for p in (t, l_):
        p.add_argument("--tau", type=float, default=0.04, help="policy target sharpness (higher: softer)")
        p.add_argument("--lam", type=float, default=0.97, help="TD(lambda) of the value target")
        p.add_argument("--value-coef", type=float, default=0.5)
        p.add_argument("--vrow-coef", type=float, default=0.5, help="weight of the value-only rows (--p-value)")
        p.add_argument("--luck-coef", type=float, default=1.0, help="share of recorded luck taken off value targets")
        p.add_argument("--aux", type=float, default=0.0, help="weight of the extra prediction heads (jvstokes: 0.25)")
        p.add_argument("--aux-lr", type=float, default=0.0, help="learning rate of the extra heads alone (0: --lr)")
    t.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    {"gen": gen, "train": train, "loop": loop, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
