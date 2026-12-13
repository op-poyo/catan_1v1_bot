"""FastAPI server: play against a bot in the browser."""

from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..bots import BOTS, make_bot
from ..game import Action, GameState, Phase
from ..rules import PRESETS, get_rules
from .describe import describe

STATIC = Path(__file__).parent / "static"


class NewGame(BaseModel):
    bot: str = "mcts"
    rules: str = "colonist_1v1"
    rule_overrides: dict = Field(default_factory=dict)
    human_seat: int = 0
    seed: int | None = None
    think_time: float = Field(1.0, gt=0, le=10)
    bot_delay: float = Field(0.35, ge=0, le=5)


def available_bots() -> list:
    """Bots the UI can offer; ``rl`` and ``az`` only when torch and their trained models are present."""
    names = sorted(BOTS)
    try:
        import torch  # noqa: F401

        from ..rl.alphazero import DEFAULT_AZ_MODEL
        from ..rl.model import DEFAULT_MODEL

        missing = {"rl": DEFAULT_MODEL, "az": DEFAULT_AZ_MODEL}
        names = [n for n in names if not (n in missing and not os.path.exists(missing[n]))]
    except ImportError:
        names = [n for n in names if n not in ("rl", "az")]
    return names


class ActionIn(BaseModel):
    kind: str
    value: object = None


RULE_BOUNDS = {
    "bank_size": 50,
    "vp_to_win": 30,
    "max_turns": 2000,
    "max_roads": 30,
    "max_settlements": 10,
    "max_cities": 10,
}


def _check_bounds(rules) -> None:
    for name, hi in RULE_BOUNDS.items():
        if not 1 <= getattr(rules, name) <= hi:
            raise ValueError(f"{name} must be between 1 and {hi}")
    if sum(rules.dev_deck) > 60 or any(c < 0 for c in rules.dev_deck):
        raise ValueError("dev_deck must have 0-60 cards")


class GameSession:
    def __init__(self, cfg: NewGame) -> None:
        self.id = uuid.uuid4().hex[:10]
        self.rules = get_rules(cfg.rules, **cfg.rule_overrides)
        _check_bounds(self.rules)
        self.state = GameState(self.rules, seed=cfg.seed)
        self.human = cfg.human_seat
        kwargs = {"time_limit": cfg.think_time} if cfg.bot == "mcts" else {}
        self.bot = make_bot(cfg.bot, **kwargs)
        self.bot_name = cfg.bot
        if self.bot.observes:
            self.bot.new_game(self.state, 1 - self.human)
        self.bot_delay = cfg.bot_delay
        self.names = ["You", "Bot"] if self.human == 0 else ["Bot", "You"]
        self.log: list = []
        self.lock = threading.Lock()
        self.thinking = False
        self.error: str | None = None
        self.version = 0

    def _apply(self, action: Action) -> None:
        before = self.state.copy()
        self.state.apply(action)
        if self.bot.observes:
            self.bot.observe(before, action, self.state)
        self.log.append({"player": before.decider(), "text": describe(before, self.state, action, self.names)})
        if self.state.is_over:
            w = self.state.winner
            self.log.append({"player": w, "text": "Game over: draw" if w is None else f"{self.names[w]} won!"})
        self.version += 1

    def human_action(self, action: Action) -> None:
        with self.lock:
            s = self.state
            if s.is_over:
                raise HTTPException(400, "game is over")
            if self.thinking or s.decider() != self.human:
                raise HTTPException(409, "not your turn")
            if not s.is_legal(action):
                raise HTTPException(400, f"illegal action {action.kind.name}")
            self._apply(action)
        self.start_bot()

    def start_bot(self) -> None:
        with self.lock:
            if self.thinking or self.state.is_over or self.state.decider() == self.human:
                return
            self.thinking = True
        threading.Thread(target=self._bot_loop, daemon=True).start()

    def _bot_loop(self) -> None:
        try:
            while True:
                with self.lock:
                    if self.state.is_over or self.state.decider() == self.human:
                        return
                    snapshot = self.state.copy()
                action = self.bot.decide(snapshot)
                time.sleep(self.bot_delay)
                with self.lock:
                    self._apply(action)
        except Exception as exc:  # pragma: no cover - surfaced to the UI
            self.error = repr(exc)
        finally:
            with self.lock:
                self.thinking = False
                self.version += 1

    def view(self) -> dict:
        with self.lock:
            s = self.state
            h = self.human
            players = []
            for p in range(2):
                pl = s.players[p]
                mine = p == h
                players.append(
                    {
                        "name": self.names[p],
                        "hand": pl.hand,  # 1v1 hands are fully trackable, so both are shown
                        "cards": sum(pl.hand),
                        "dev": pl.dev if mine else None,
                        "dev_new": pl.dev_new if mine else None,
                        "dev_count": sum(pl.dev),
                        "knights": pl.knights,
                        "road_length": pl.road_length,
                        "vp": s.victory_points(p) if (mine or s.is_over) else s.visible_vp(p),
                        "visible_vp": s.visible_vp(p),
                        "roads_left": pl.roads_left,
                        "settlements_left": pl.settlements_left,
                        "cities_left": pl.cities_left,
                        "longest_road": s.longest_road_holder == p,
                        "largest_army": s.largest_army_holder == p,
                        "ratios": s.trade_ratios(p),
                    }
                )
            my_turn = not s.is_over and not self.thinking and s.decider() == h
            return {
                "id": self.id,
                "version": self.version,
                "human": h,
                "bot": self.bot_name,
                "rules": self.rules.to_dict(),
                "board": s.board.to_dict(),
                "robber": s.robber,
                "vertex_owner": s.vertex_owner,
                "vertex_level": s.vertex_level,
                "edge_owner": s.edge_owner,
                "phase": s.phase.name,
                "current": s.current,
                "decider": s.decider() if not s.is_over else None,
                "turn": s.turn,
                "last_roll": s.last_roll,
                "winner": s.winner,
                "game_over": s.is_over,
                "players": players,
                "bank": s.bank,
                "dev_deck": len(s.dev_deck),
                "pending_trade": s.pending_trade,
                "discard_pending": s.discard_pending,
                "free_roads": s.free_roads if s.phase == Phase.ROAD_BUILDING else 0,
                "trades_proposed": s.trades_proposed,
                "thinking": self.thinking,
                "my_turn": my_turn,
                "legal": [a.to_json() for a in s.legal_actions()] if my_turn else [],
                "log": self.log[-200:],
                "error": self.error,
            }


def create_app() -> FastAPI:
    app = FastAPI(title="Catan 1v1 bot")
    games: dict = {}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/options")
    def options():
        return {"bots": available_bots(), "rules": {k: v.to_dict() for k, v in PRESETS.items()}}

    @app.post("/api/games")
    def new_game(cfg: NewGame):
        if cfg.bot not in available_bots():
            raise HTTPException(400, f"unknown bot {cfg.bot}")
        if cfg.human_seat not in (0, 1):
            raise HTTPException(400, "human_seat must be 0 or 1")
        try:
            g = GameSession(cfg)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        games[g.id] = g
        g.start_bot()
        return g.view()

    def get(game_id: str) -> GameSession:
        g = games.get(game_id)
        if g is None:
            raise HTTPException(404, "game not found")
        return g

    @app.get("/api/games/{game_id}")
    def view(game_id: str):
        return get(game_id).view()

    @app.post("/api/games/{game_id}/actions")
    def act(game_id: str, body: ActionIn):
        g = get(game_id)
        try:
            action = Action.from_json(body.model_dump())
        except (KeyError, TypeError) as exc:
            raise HTTPException(400, f"bad action: {exc}") from exc
        g.human_action(action)
        return g.view()

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
