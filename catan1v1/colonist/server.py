"""Local helper for the overlay extension (Colonist and VINCO): receives game data, returns the model's advice.

Run: python -m catan1v1.colonist.server [--model models/net_a4.pt] [--port 8765]
Colonist game messages are saved locally, one file per game (JSON lines), to the `games` folder next to the program
(CATAN_ADVISOR_GAMES=<folder> to change it, =0 to turn it off), so finished games can be replayed and reviewed.
Login and chat traffic is never decoded or kept. Nothing is ever sent to either site.
If advice fails, the error is shown in the panel and the traceback printed here. CATAN_ADVISOR_DUMP=<file> also
saves the failing Colonist game state to that file, so the failure can be replayed.
VINCO (catan.dcog.com) support is off unless CATAN_ADVISOR_VINCO=1.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import copy
import itertools
import json
import os
import sys
import threading
import time
import traceback

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .advisor import DEFAULT_MODEL, Advisor, Cancelled
from .analyse import Library, attach, winner
from .four import Advisor4, Review4, is_four
from .luck import Luck
from .review import Review
from .state import TS_OVER, ColonistGame
from .svg import render
from .twosheep import TwoSheepGame
from .vinco import VincoGame
from .wire import game_message


def _failed(e: Exception, where: str) -> dict:
    traceback.print_exc(file=sys.stderr)
    return {"ok": False, "error": f"advisor error at {where}: {type(e).__name__}: {e}"}


def games_folder() -> str:
    """``games`` next to the exe, or in the current folder when run from source."""
    base = os.path.dirname(sys.executable) if getattr(sys, "frozen", False) else os.getcwd()
    return os.path.join(base, "games")


def load_game(path: str) -> list[dict]:
    """The messages of one saved game, in order (feed them to a fresh ``ColonistGame``), without the advice lines."""
    with open(path) as f:
        msgs = [json.loads(line) for line in f if line.strip()]
    return [m for m in msgs if "advice" not in m]


def create_app(model: str = DEFAULT_MODEL) -> FastAPI:
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"chrome-extension://.*|https://colonist\.io|https://catan\.dcog\.com",
                       allow_methods=["*"], allow_headers=["*"])  # fmt: skip
    adv = Advisor(model)
    adv.warm()
    game = ColonistGame()
    review = Review(adv.move_text, adv.after_values)
    adv4, review4 = Advisor4(), Review4()  # 3-4 player games
    luck = Luck()
    lock = threading.Lock()
    trace = os.environ.get("CATAN_ADVISOR_TRACE")  # optional: append one line of advice per update (no game data)
    dump = os.environ.get("CATAN_ADVISOR_DUMP")  # optional: save the game state when advice fails
    games_dir = os.environ.get("CATAN_ADVISOR_GAMES", games_folder())
    saved = {"id": None, "file": None}
    live = {"t": 0.0, "over": True}
    if games_dir != "0":  # analysis waits while a game is in progress (not over, and a message in the last 90 s)
        lib = Library(games_dir, model, busy=lambda: not live["over"] and time.monotonic() - live["t"] < 90)
        attach(app, lib)
        atexit.register(lib.stop)

    def save(m: dict) -> None:
        """Append one game message to the current game's file (a new file for each new game or reload)."""
        if games_dir == "0":
            return
        try:
            if saved["id"] != game.game_id or saved["file"] is None:
                os.makedirs(games_dir, exist_ok=True)
                saved["id"] = game.game_id
                saved["file"] = os.path.join(games_dir, time.strftime("%Y%m%d-%H%M%S") + f"-{game.game_id}.jsonl")
            with open(saved["file"], "a") as f:
                f.write(json.dumps(m, default=str) + "\n")
        except OSError as e:
            print(f"could not save the game: {e}", file=sys.stderr)

    def where() -> str:
        try:
            cs, ps = game.gs["currentState"], game.gs["playerStates"]
            acts = "/".join(str(ps[str(c)].get("actionState")) for c in game.order)
            return f"turn state {cs.get('turnState')}, action states {acts}"
        except Exception:
            return "unknown state"

    def advise(game: ColonistGame) -> dict:
        try:
            if is_four(game):
                adv4.quick = adv.quick
                return adv4.advise(game)
            return adv.advise(game)
        except Cancelled:
            raise
        except Exception as e:
            out = _failed(e, where())
            if dump and game.ready:
                with open(dump, "w") as f:
                    json.dump({"me": game.me, "order": game.order, "settings": game.settings, "gameState": game.gs}, f)
                out["error"] += f" (state saved to {dump})"
            return out

    def set_sims(body: dict) -> None:
        """The panel's strength buttons: search sims per move (0 = the net alone)."""
        if isinstance(body.get("sims"), int):
            adv.sims = max(0, min(2000, body["sims"]))

    last: dict = {"ok": False, "error": "waiting for a Colonist game (open or reload the game tab)"}

    # Each new position gets the net's instant answer (``adv.quick``) at once, then a worker thread searches it and
    # replaces the answer (``pending`` until then), then searches ahead (``adv.ponder``) until the next position.
    pub = threading.Lock()  # guards ``last`` between the request thread and the worker
    ids = itertools.count(1)
    work: dict = {"thread": None, "stop": threading.Event()}

    def decorate(snap: ColonistGame, out: dict, quick: bool = False) -> dict:
        """The game review, luck report, map and trace line for one piece of advice."""
        if snap.ready and not quick and is_four(snap):
            try:
                out["review"] = review4.update(snap, out, adv4.last)
            except Exception as e:
                out["review_error"] = str(e)
        elif snap.ready and not quick:
            try:
                out["review"] = review.update(snap, out, adv._last)
            except Exception as e:
                out["review_error"] = str(e)
            try:
                out["luck"] = luck.update(snap, out)
            except Exception as e:  # the advice still stands without the luck report
                out["luck_error"] = str(e)
        if snap.ready and [m.get("text") for m in out.get("moves") or []] == ["Game over"]:
            try:
                w = winner(snap)
                out["result"] = None if w is None else int(w == snap.me)
            except Exception:  # noqa: BLE001  (the panel shows the game as over without a result)
                pass
            if saved["file"] and saved["id"] == snap.game_id:
                out["game_file"] = os.path.basename(saved["file"])
        if snap.game_id is not None:
            out["game_id"] = str(snap.game_id)
        if snap.ready:
            try:
                extra = [(b["i"], b, col) for key, col in (("options", snap.me), ("threats", snap.opp))
                         for r in out.get(key) or [] for b in r.get("best", []) if "i" in b]  # fmt: skip
                out["svg"] = render(snap, out.get("moves") or [], out.get("line"), extra)
            except Exception as e:  # the panel still works without the map
                out["svg_error"] = str(e)
        if trace and not quick:
            with open(trace, "a") as f:
                keep = ("ok", "error", "win", "my_turn", "legal_mismatch", "svg_error")
                row = {k: out.get(k) for k in keep}
                gs = snap.gs or {}
                cs, ps = gs.get("currentState", {}), gs.get("playerStates", {})
                row["state"] = [cs.get("turnState"), {c: ps[c].get("actionState") for c in ps}]
                row["moves"] = [(m["text"], m["p"]) for m in out.get("moves", [])[:3]]
                f.write(json.dumps(row) + "\n")
        return out

    def worker(snap: ColonistGame, stop: threading.Event) -> None:
        adv.stop = stop.is_set
        try:
            full = decorate(snap, advise(snap))
            if full.get("ok") and full.get("win") is not None and snap.game_id == game.game_id:
                cs = (snap.gs or {}).get("currentState") or {}
                save({"advice": {"win": full["win"], "my_turn": bool(full.get("my_turn")), "sims": full.get("sims"),
                                 "turn": cs.get("completedTurns")}})  # fmt: skip
            with pub:
                if not stop.is_set():
                    last.clear()
                    last.update(full, pending=False, id=next(ids))
            if not is_four(snap):
                adv.ponder()
        except Cancelled:
            pass
        except Exception as e:  # the instant answer stays up
            with pub:
                last["pending"] = False
            print(f"search failed: {e}", file=sys.stderr)
        finally:
            adv.stop = lambda: False

    def stop_work() -> None:
        t = work["thread"]
        if t is not None:
            work["stop"].set()
            t.join()
            work["thread"] = None

    atexit.register(stop_work)  # a search still running in C++ at exit would abort the process

    def start_work(snap: ColonistGame) -> None:
        work["stop"] = threading.Event()
        adv.status = {}
        work["thread"] = threading.Thread(target=worker, args=(snap, work["stop"]), daemon=True)
        work["thread"].start()

    @app.post("/frames")
    async def frames(req: Request):
        body = await req.json()
        with lock:
            set_sims(body)
            changed = False
            for b64 in body.get("frames", []):
                try:
                    m = game_message(base64.b64decode(b64))
                    if m is not None:
                        live["t"] = time.monotonic()
                        changed |= game.feed(m)
                        live["over"] = not game.ready or (game.gs.get("currentState") or {}).get("turnState") == TS_OVER
                        if game.ready:
                            save(m)
                except Exception as e:
                    stop_work()
                    with pub:
                        last.clear()
                        last.update(_failed(e, "reading a game message"), id=next(ids))
                        return dict(last)
            if changed or body.get("refresh"):
                t0 = time.perf_counter()
                stop_work()
                t1 = time.perf_counter()
                snap = copy.deepcopy(game)
                adv.quick = True
                try:
                    first = decorate(snap, advise(snap), quick=True)
                finally:
                    adv.quick = False
                first["ms"] = {"wait": round(1000 * (t1 - t0)), "first": round(1000 * (time.perf_counter() - t1))}
                with pub:
                    keep = {k: last[k] for k in ("review", "luck") if k in last}
                    if first.get("quick") and last.get("win") is not None:
                        first["win"] = last["win"]  # the net alone swings ~10 points from the search: wait for it
                    last.clear()
                    last.update(keep, **first, pending=True, id=next(ids))
                start_work(snap)
            with pub:
                out = dict(last)
            if out.get("pending"):
                out["progress"] = dict(adv.status)
            return out

    vinco = VincoGame()
    vinco_on = os.environ.get("CATAN_ADVISOR_VINCO") == "1"
    vlast: dict = {"ok": False, "error": "waiting for a VINCO game (open or reload the game page)"}

    @app.post("/vinco")
    async def vinco_matches(req: Request):
        if not vinco_on:
            return {"ok": False, "error": "VINCO support is off (start the helper with CATAN_ADVISOR_VINCO=1)"}
        body = await req.json()
        with lock:
            stop_work()
            set_sims(body)
            changed = False
            for m in body.get("matches", []):
                try:
                    changed |= vinco.feed(m)
                except RuntimeError as e:  # the VINCO tracker's errors
                    vlast.clear()
                    vlast.update(ok=False, error=f"could not follow the game: {e}")
                    return vlast
            if changed or body.get("refresh"):
                vlast.clear()
                try:
                    vlast.update(adv.advise_vinco(vinco))
                except Exception as e:
                    vlast.update(_failed(e, "VINCO advice"))
            return vlast

    sheep = TwoSheepGame()
    slast: dict = {"ok": False, "error": "waiting for a TwoSheep game (open or reload the game page)"}

    @app.post("/twosheep")
    async def twosheep(req: Request):
        body = await req.json()
        with lock:
            stop_work()
            set_sims(body)
            changed = bool(body.get("game")) and sheep.feed(body)
            if changed or body.get("refresh"):
                slast.clear()
                try:
                    slast.update(adv.advise_twosheep(sheep))
                except Exception as e:
                    slast.update(_failed(e, "TwoSheep advice"))
            return slast

    @app.get("/health")
    def health():
        return {"ok": True}

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    uvicorn.run(create_app(a.model), host="127.0.0.1", port=a.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
