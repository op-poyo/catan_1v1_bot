"""Command line: ``catan1v1 serve`` and ``catan1v1 bench``."""

from __future__ import annotations

import argparse
import time

from .bots import BOTS, make_bot
from .rules import PRESETS, get_rules
from .simulate import match, win_rate_interval


def _bot(name: str, think: float, seed: int, model: str | None = None):
    if name in ("rl", "az"):
        return make_bot(name, path=model)
    if name == "mcts":
        return make_bot(name, time_limit=think, seed=seed)
    if name == "random":
        return make_bot(name, seed=seed)
    return make_bot(name)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="catan1v1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="run the web UI")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)

    bp = sub.add_parser("bench", help="play bot-vs-bot games")
    bp.add_argument("a", choices=sorted(BOTS))
    bp.add_argument("b", choices=sorted(BOTS))
    bp.add_argument("--games", type=int, default=20)
    bp.add_argument("--rules", default="colonist_1v1", choices=sorted(PRESETS))
    bp.add_argument("--think", type=float, default=0.5, help="MCTS seconds per decision")
    bp.add_argument("--seed", type=int, default=0)
    bp.add_argument("--workers", type=int, default=1, help="parallel processes")
    bp.add_argument("--model", default=None, help="network file for the rl bot (default models/rl.pt)")
    bp.add_argument("-v", "--verbose", action="store_true")

    tp = sub.add_parser("tune", help="tune heuristic weights by self-play")
    tp.add_argument("--generations", type=int, default=20)
    tp.add_argument("--population", type=int, default=8)
    tp.add_argument("--games", type=int, default=400, help="screening games per candidate")
    tp.add_argument("--confirm-games", type=int, default=2000)
    tp.add_argument("--sigma", type=float, default=0.2, help="log-scale perturbation size")
    tp.add_argument("--rules", default="colonist_1v1", choices=sorted(PRESETS))
    tp.add_argument("--start", help="weights JSON to start from")
    tp.add_argument("--out", default="weights.json")
    tp.add_argument("--workers", type=int, default=1)
    tp.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    if args.cmd == "tune":
        from .bots.analysis import DEFAULT_WEIGHTS
        from .tune import load, save, tune

        best = tune(
            generations=args.generations,
            population=args.population,
            games=args.games,
            confirm_games=args.confirm_games,
            sigma=args.sigma,
            start=load(args.start) if args.start else DEFAULT_WEIGHTS,
            rules=get_rules(args.rules),
            workers=args.workers,
            seed=args.seed,
        )
        save(best, args.out)
        print(f"saved {args.out}")
        return
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("catan1v1.server.app:app", host=args.host, port=args.port)
        return

    rules = get_rules(args.rules)
    t0 = time.perf_counter()
    wa, wb, d, results = match(
        _bot(args.a, args.think, args.seed, args.model),
        _bot(args.b, args.think, args.seed + 1, args.model),
        args.games,
        rules,
        seed=args.seed,
        verbose=args.verbose,
        workers=args.workers,
    )
    n = len(results)
    avg_turns = sum(r.turns for r in results) / max(1, n)
    print(f"{args.a} (A) vs {args.b} (B) over {n} games [{rules.name}]")
    print(f"  A wins: {wa} ({100 * wa / n:.0f}%)  B wins: {wb} ({100 * wb / n:.0f}%)  draws: {d}")
    lo, hi = win_rate_interval(wa + d / 2, n)
    print(f"  A win rate: {(wa + d / 2) / n:.1%} (95% CI {lo:.1%} to {hi:.1%})")
    print(f"  avg turns: {avg_turns:.1f}  total time: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
