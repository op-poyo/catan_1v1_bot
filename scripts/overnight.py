"""Overnight strategy search on the C simulator.

Stages (each appends JSON lines to results/overnight/<stage>.jsonl):
  1. variants   every archetype at several lean amounts plus jittered copies, vs a mixed pool
  2. roundrobin top variants and the full archetypes play each other
  3. search     evolution strategy around the leaders, vs the strongest pool, until the deadline
  4. final      ablations of the champion and baseline, plus a large fresh-seed confirmation

Usage: python scripts/overnight.py --deadline 2026-12-08T06:15
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import random
import time

from catan1v1 import fast
from catan1v1 import strategies as S

OUT = "results/overnight"
FAMILIES = [k for k in S.ARCHETYPES if k != "balanced"]


def log(stage: str, row: dict) -> None:
    with open(os.path.join(OUT, f"{stage}.jsonl"), "a") as f:
        f.write(json.dumps(row) + "\n")


def say(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def vs_pool(d: dict, pool: dict, games: int, seed: int) -> tuple:
    """Mean score against every pool member, and the per-opponent scores."""
    p = S.to_params(d)
    per = {}
    for i, (name, od) in enumerate(pool.items()):
        per[name] = fast.match(p, S.to_params(od), games, seed=seed + i * 1_000_003)["score_a"]
    return sum(per.values()) / len(per), per


def stage_variants(games: int) -> dict:
    rng = random.Random(1)
    variants = {"baseline": S.baseline()}
    for i in range(6):
        variants[f"baseline~j{i}"] = S.jitter(S.baseline(), rng, 0.1)
    for fam in FAMILIES:
        for amt in (0.1, 0.25, 0.5, 0.75, 1.0, 1.25):
            variants[f"{fam}@{amt}"] = S.lean(fam, amt)
        for i in range(6):
            variants[f"{fam}@0.25~j{i}"] = S.jitter(S.lean(fam, 0.25), rng, 0.1)
    pool = {"baseline": S.baseline(), **{f"{f}@0.5": S.lean(f, 0.5) for f in FAMILIES}}
    results = {}
    for name, d in variants.items():
        t0 = time.time()
        score, per = vs_pool(d, pool, games, seed=10_000_000)
        results[name] = score
        log("variants", {"name": name, "score": score, "per_opponent": per, "games": games * len(pool), "params": d})
        say(f"variant {name:28s} {score:.4f} ({time.time() - t0:.0f}s)")
    return {"variants": variants, "scores": results}


def stage_roundrobin(variants: dict, scores: dict, top: int, games: int) -> dict:
    names = sorted(scores, key=scores.get, reverse=True)[:top]
    names += [f"{f}@1.0" for f in FAMILIES if f"{f}@1.0" not in names]
    if "baseline" not in names:
        names.append("baseline")
    table = {n: {} for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r = fast.match(S.to_params(variants[a]), S.to_params(variants[b]), games, seed=20_000_000 + 7 * i)
            table[a][b], table[b][a] = r["score_a"], 1 - r["score_a"]
            log("roundrobin", {"a": a, "b": b, "score_a": r["score_a"], "games": games})
    avg = {n: sum(table[n].values()) / len(table[n]) for n in names}
    for n in sorted(avg, key=avg.get, reverse=True):
        say(f"round robin {n:28s} {avg[n]:.4f}")
    return {"names": names, "avg": avg}


def es_search(starts: dict, pool: dict, deadline: float, games: int, pop: int, sigma: float) -> dict:
    """(mu, lambda) evolution strategy with fresh-seed confirmation of each generation's best."""
    keys = list(S.baseline())
    best = {}
    gen = 0
    means = {n: dict(d) for n, d in starts.items()}
    sig = dict.fromkeys(starts, sigma)
    rng = random.Random(3)
    while time.time() < deadline:
        for run, mean in means.items():
            if time.time() >= deadline:
                break
            gen += 1
            cands = []
            for _ in range(pop):
                c = {}
                for k in keys:
                    v = mean[k]
                    if k == "allow_trades":
                        c[k] = 1.0 - v if rng.random() < 0.1 else v
                    elif k == "knight_eager":
                        c[k] = 1.0 - v if rng.random() < 0.1 else v
                    elif k == "max_proposals":
                        c[k] = float(min(3, max(0, round(v + rng.choice([-1, 0, 0, 0, 0, 1])))))
                    elif k == "extra_road_priority":
                        c[k] = max(0.0, v + rng.gauss(0, sig[run] * 0.5)) if v > 0 or rng.random() < 0.1 else 0.0
                    elif k in ("accept_margin", "robber_steal_bonus", "hand_card_value", "overflow_penalty"):
                        c[k] = max(0.0, v + rng.gauss(0, sig[run] * 0.5))
                    else:
                        c[k] = max(0.01, v * math.exp(rng.gauss(0, sig[run])))
                cands.append(c)
            seed = 30_000_000 + gen * 10_007
            scored = sorted(((vs_pool(c, pool, games, seed)[0], i) for i, c in enumerate(cands)), reverse=True)
            mean_score = vs_pool(mean, pool, games, seed)[0]
            elite = [cands[i] for _, i in scored[: max(2, pop // 4)]]
            top_score, top_i = scored[0]
            if top_score > mean_score:
                means[run] = {k: sum(e[k] for e in elite) / len(elite) for k in keys}
                for k in ("allow_trades", "knight_eager"):
                    means[run][k] = float(round(means[run][k]))
                means[run]["max_proposals"] = float(round(means[run]["max_proposals"]))
                sig[run] = min(0.3, sig[run] * 1.05)
            else:
                sig[run] = max(0.03, sig[run] * 0.85)
            # confirm the new mean on fresh seeds so lucky candidates do not win
            conf, per = vs_pool(means[run], pool, games * 2, 40_000_000 + gen * 10_007)
            row = {"run": run, "gen": gen, "mean_score_before": mean_score, "top_candidate": top_score}
            log("search", {**row, "confirmed": conf, "sigma": sig[run], "per_opponent": per, "params": means[run]})
            if conf > best.get(run, (-1, None))[0]:
                best[run] = (conf, dict(means[run]))
            say(f"search {run:24s} gen {gen:4d} cand {top_score:.4f} mean {mean_score:.4f} confirmed {conf:.4f} "
                f"sigma {sig[run]:.3f}")  # fmt: skip
    return best


def stage_final(champion: dict, pool: dict, games: int) -> None:
    base = S.baseline()
    for who, d in (("champion", champion), ("baseline", base)):
        ref, _ = vs_pool(d, pool, games, 50_000_000)
        log("final", {"who": who, "ablation": None, "score": ref})
        say(f"final {who} reference {ref:.4f}")
        for ab in S.ABLATIONS:
            sc, per = vs_pool(S.ablate(d, ab), pool, games, 50_000_000)
            log("final", {"who": who, "ablation": ab, "score": sc, "delta": sc - ref, "per_opponent": per})
            say(f"final {who} {ab:20s} {sc:.4f} ({sc - ref:+.4f})")
    r = fast.match(S.to_params(champion), S.to_params(base), games * 20, seed=60_000_000)
    log("final", {"who": "champion_vs_baseline", **r})
    say(f"champion vs baseline over {r['games']} fresh games: {r['score_a']:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", required=True, help="local ISO time to stop the search stage")
    ap.add_argument("--final-minutes", type=float, default=35)
    ap.add_argument("--games", type=int, default=20000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    deadline = dt.datetime.fromisoformat(a.deadline).timestamp()

    v = stage_variants(a.games)
    rr = stage_roundrobin(v["variants"], v["scores"], top=30, games=a.games // 2)
    ranked = sorted(rr["avg"], key=rr["avg"].get, reverse=True)

    # one search run per distinct family among the leaders
    starts, fams = {}, set()
    for n in ranked:
        fam = n.split("@")[0].split("~")[0]
        if fam not in fams:
            fams.add(fam)
            starts[n] = v["variants"][n]
        if len(starts) == 3:
            break
    pool = {n: v["variants"][n] for n in ranked[:8]}
    pool["baseline"] = S.baseline()
    for f in ("ows_dev", "wood_brick_expand", "port_trader"):
        pool.setdefault(f"{f}@0.5", S.lean(f, 0.5))
    with open(os.path.join(OUT, "search_pool.json"), "w") as f:
        json.dump(pool, f, indent=1)
    say(f"search starts: {list(starts)}; pool: {list(pool)}")
    best = es_search(starts, pool, deadline - a.final_minutes * 60, games=a.games // 4, pop=12, sigma=0.12)

    run, (score, champion) = max(best.items(), key=lambda kv: kv[1][0])
    with open(os.path.join(OUT, "champion.json"), "w") as f:
        json.dump({"from_run": run, "confirmed_pool_score": score, "params": champion,
                   "all_runs": {k: {"score": s, "params": p} for k, (s, p) in best.items()}}, f, indent=1)  # fmt: skip
    say(f"champion from {run}: pool score {score:.4f}")
    stage_final(champion, pool, a.games // 2)
    say("done")


if __name__ == "__main__":
    main()
