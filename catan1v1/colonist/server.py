"""Local helper for the Colonist overlay extension: receives game frames, returns the model's advice.

Run: python -m catan1v1.colonist.server [--model models/hex2_u425.pt] [--port 8765]
Frames are only decoded in memory; nothing is logged or written to disk.
"""

from __future__ import annotations

import argparse
import base64
import threading

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from .advisor import DEFAULT_MODEL, Advisor
from .state import ColonistGame
from .svg import render
from .wire import game_message


def create_app(model: str = DEFAULT_MODEL) -> FastAPI:
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origin_regex=r"chrome-extension://.*|https://colonist\.io",
                       allow_methods=["*"], allow_headers=["*"])  # fmt: skip
    adv = Advisor(model)
    game = ColonistGame()
    lock = threading.Lock()
    last: dict = {"ok": False, "error": "waiting for a Colonist game (open or reload the game tab)"}

    @app.post("/frames")
    async def frames(req: Request):
        body = await req.json()
        with lock:
            changed = False
            for b64 in body.get("frames", []):
                m = game_message(base64.b64decode(b64))
                if m is not None and game.feed(m):
                    changed = True
            if changed or body.get("refresh"):
                last.clear()
                last.update(adv.advise(game))
                if game.ready:
                    try:
                        last["svg"] = render(game, (last.get("moves") or [None])[0])
                    except Exception as e:  # the panel still works without the map
                        last["svg_error"] = str(e)
            return last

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
