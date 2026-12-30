"""Game analysis: replay the advisor's saved Colonist games and show them in a local web page (``/analysis``).

Each game is replayed through the advisor as if live: your win chance at every position, the top moves, the moves
that cost you win chance, luck, and each turn where a sure win was on the board but the turn ended without it.
Across finished games: how often you won from each win-chance band, which shows whether the estimates run high or
low. Results are cached in ``.analysis`` inside the games folder, so each game is analysed once. After an update,
old results are kept; games analysed before a change listed in ``CHANGES`` as worth a rescan are marked on the page,
and are redone only when you ask.

    python -m catan1v1.colonist.analyse [games folder]      (the Windows build: catan-colonist-advisor.exe --analyse)
"""

from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import os
import threading
import time
import webbrowser

from .luck import Luck
from .review import LOSS_SHOWN, Review, _dice, _signature, played_action
from .state import DEV, DEV_NAME, RES_NAME, TS_OVER, ColonistGame, D, _seq
from .svg import render

VERSION = 13
# Each analysis version: the advisor release, what changed, and whether older results are worth redoing for it
# (a new net, or a change to the win chances or move costs; not just extra information).
CHANGES = [
    {"version": 1, "advisor": "0.6.0", "rescan": True, "what": "First analysis (100 sims per position)"},
    {"version": 2, "advisor": "0.6.1", "rescan": True,
     "what": "Move costs judged against the advisor's best move from the same search; 200 sims per position"},
    {"version": 3, "advisor": "0.6.2", "rescan": True,
     "what": "Forced moves valued by the net, not 50%: fixes false swings and costly moves"},
    {"version": 4, "advisor": "0.6.4", "rescan": False,
     "what": "Both players' resources and dev cards in the replay; search value scaling from 0.6.3 (small)"},
    {"version": 5, "advisor": "0.6.6", "rescan": False, "what": "The replay shows who rolled"},
    {"version": 6, "advisor": "0.6.7", "rescan": False,
     "what": "Turn log of every move; your move and the advisor's on the board; game score; opening grade"},
    {"version": 7, "advisor": "0.6.8", "rescan": True,
     "what": "Costly moves rechecked with a deeper search; move types; why the advisor's spot is better"},
    {"version": 8, "advisor": "0.6.9", "rescan": True,
     "what": "Robber moves judged against the advisor's listed move, not a tile it rules out as worse"},
    {"version": 9, "advisor": "0.6.11", "rescan": True,
     "what": "Card luck: cards your tiles paid against expected, in total and by tile"},
    {"version": 10, "advisor": "0.6.13", "rescan": False, "what": "Each listed move's own win chance in the replay"},
    {"version": 11, "advisor": "0.6.16", "rescan": False,
     "what": "Opening review: pips, resources and port of each of your settlements"},
    {"version": 12, "advisor": "0.6.18", "rescan": False,
     "what": "Advisor plans include bank trades and dev-card steps; opening drills on new boards"},
    {"version": 13, "advisor": "0.6.22", "rescan": True,
     "what": "Reasons for each move: why the advisor's move beats yours, in plain words"},
]  # fmt: skip
SIMS = 200
LOW = 10  # win chance (%) below which a won game counts as a comeback
LOG_WINNER = 45
VP_WEIGHT = {"0": 1, "1": 2, "2": 1, "3": 2, "4": 2}  # settlements, cities, VP cards, longest road, largest army
PAGE = os.path.join(os.path.dirname(__file__), "analysis.html")
SETUP = (D.P_SETUP_SETTLE, D.P_SETUP_ROAD)
BANDS = ((10, "blunder"), (5, "mistake"), (2, "inaccuracy"))  # win-chance points a move cost; less is "best"
PHASES = ("Setup", "Early", "Mid", "Late")


def band(loss: float) -> str:
    return next((b for top, b in BANDS if loss >= top), "best")


def game_phase(m: dict, turns: int) -> str:
    """Setup, or which third of the game a judged move came in."""
    if m.get("type") == "Setup" or m.get("phase") in SETUP:
        return "Setup"
    return PHASES[1 + min(2, int(3 * (m.get("turn") or 0) / max(1, turns)))]


GRADES = ((2, "A"), (5, "B"), (10, "C"), (20, "D"))  # opening grade by win-chance points lost in setup; else E
DEEP = 1600  # sims per move when rechecking a costly move
RECHECK = 10  # the costliest moves of a game that get the deeper recheck
PIP = {n: 6 - abs(7 - n) for n in range(2, 13)}  # dots on a number token: its rolls out of 36
KINDS = {"bank_trade": "Bank trades", "build_settlement": "Building", "build_city": "Building",
         "build_road": "Building", "buy_dev": "Dev cards", "play_knight": "Dev cards",
         "play_road_building": "Dev cards", "play_year_of_plenty": "Dev cards", "play_monopoly": "Dev cards",
         "move_robber": "Robber"}  # fmt: skip


def grade(lost: int) -> str:
    return next((g for top, g in GRADES if lost <= top), "E")


def move_type(phase: int, played: str, best: str) -> str:
    """Which kind of decision a move was, for "where you lose points"."""
    if phase in SETUP:
        return "Setup"
    if phase == D.P_ROBBER:
        return "Robber"
    if played == "end_turn":
        return "Ending the turn"
    return KINDS.get(best if played == "roll" else played, "Other")


def spot(game: ColonistGame, corner: int) -> dict:
    """A building spot in plain terms: dots of production, its tiles, what it adds to your resources, its port."""
    b = game.board()
    tiles = [i for i, ns in enumerate(b["hex_nodes"]) if corner in ns and b["resources"][i] is not None]
    have = {b["resources"][i] for c, o in enumerate(b["buildings"]) if o == game.me
            for i, ns in enumerate(b["hex_nodes"]) if c in ns and b["resources"][i] is not None}  # fmt: skip
    port = next((p for p in b["ports"] if corner in p["nodes"]), None)
    return {
        "pips": sum(PIP[b["numbers"][i]] for i in tiles if i != b["robber"]),
        "tiles": [f"{b['numbers'][i]} {RES_NAME[b['resources'][i]]}" for i in tiles],
        "new": sorted({RES_NAME[b["resources"][i]] for i in tiles} - {RES_NAME[r] for r in have}),
        "port": None if port is None else "3:1" if port["resource"] is None else f"2:1 {RES_NAME[port['resource']]}",
        "robbed": b["robber"] in tiles,
    }


def robber_spot(game: ColonistGame, tile: int) -> dict:
    """What the robber on ``tile`` blocks: dots of production of theirs and of yours (a city counts twice)."""
    b = game.board()
    n, r = b["numbers"][tile], b["resources"][tile]
    blocked = {"them": 0, "you": 0}
    for c in b["hex_nodes"][tile]:
        if b["buildings"][c] is not None and n is not None:
            blocked["you" if b["buildings"][c] == game.me else "them"] += PIP[n] * b["levels"][c]
    return {"tile": "desert" if r is None else f"{n} {RES_NAME[r]}", **blocked}


def why(game: ColonistGame, codec, rec: dict) -> dict | None:
    """The plain facts behind two different placements or robber moves, for comparing them."""
    acts = [codec.encode(rec[k]) for k in ("action", "best_action")]
    kinds = {a["kind"] for a in acts}
    try:
        if kinds <= {"build_settlement", "build_city"}:
            return {"what": "spot", "you": spot(game, acts[0]["args"][0]), "best": spot(game, acts[1]["args"][0])}
        if kinds == {"move_robber"}:
            return {"what": "robber", "you": robber_spot(game, acts[0]["args"][0]),
                    "best": robber_spot(game, acts[1]["args"][0])}  # fmt: skip
    except (KeyError, IndexError, StopIteration):
        return None
    return None


def recheck(adv, moves: list[dict], stop=lambda: False) -> None:
    """Search each of the costliest moves and the advisor's best again, deeper; their costs become those."""
    worst = sorted((m for m in moves if m["loss"] >= LOSS_SHOWN and "_g" in m), key=lambda m: -m["loss"])
    for rec in worst[:RECHECK]:
        if stop():
            raise InterruptedError
        vb, va = adv.after_values(rec["_g"], [rec["best_action"], rec["action"]], DEEP)
        rec.update(quick=rec["loss"], loss=vb - va, before=vb, after=va, how="deep")


def read_game(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def winner(game: ColonistGame) -> int | None:
    """The winning colour of a finished game (the log's winner line, else the most points), or None."""
    gs = game.gs or {}
    if (gs.get("currentState") or {}).get("turnState") != TS_OVER:
        return None
    for e in reversed(_seq(gs.get("gameLogState") or {})):
        t = e.get("text") or {}
        if t.get("type") == LOG_WINNER and t.get("playerColor") is not None:
            return int(t["playerColor"])

    return max(game.order, key=lambda c: vp(gs, c))


def vp(gs: dict, c: int) -> int:
    s = (gs.get("playerStates") or {}).get(str(c), {}).get("victoryPointsState") or {}
    return sum(VP_WEIGHT.get(k, 0) * int(v) for k, v in s.items())


def meta(path: str) -> dict:
    """The opponent's name and both sides' points at the end of a saved game ({} if the file has no game)."""
    game, users = ColonistGame(), {}
    for m in read_game(path):
        p = (m.get("data") or {}).get("payload") if isinstance(m, dict) else None
        if isinstance(p, dict) and "playerUserStates" in p:
            users = {u.get("selectedColor"): u.get("username") or "" for u in p["playerUserStates"] or []}
        game.feed(m)
    if game.gs is None or game.me is None or len(game.order) != 2:
        return {}
    pts = {c: vp(game.gs, c) for c in (game.me, game.opp)}
    if (w := winner(game)) in pts:  # the winner's hidden VP cards aren't in the final state
        pts[w] = max(pts[w], game.rules()["victory_points"])
    return {"opp": users.get(game.opp, ""), "vp": [pts[game.me], pts[game.opp]]}


def _turn(game: ColonistGame) -> int:
    return int(((game.gs or {}).get("currentState") or {}).get("completedTurns") or 0)


def _names(cards) -> dict[str, int]:
    out: dict[str, int] = {}
    for c in cards:
        if c in DEV:
            out[DEV_NAME[DEV[c]]] = out.get(DEV_NAME[DEV[c]], 0) + 1
    return out


def hands(game: ColonistGame, opp: dict | None) -> dict | None:
    """Both players' resources and dev cards; the opponent's unplayed dev cards only as a count and the odds."""
    try:
        res = game.hands()
    except Exception:  # noqa: BLE001  (a position whose hands don't add up gets none)
        return None
    side = {}
    for who, col in (("you", game.me), ("them", game.opp)):
        held, used = game._devs(col)
        side[who] = {"res": {RES_NAME[r]: int(res[col][r]) for r in range(5)}, "played": _names(used)}
        if who == "you":
            side[who]["dev"] = _names(held)
        else:
            side[who]["dev_hidden"] = len(held)
            side[who]["odds"] = [d for d in (opp or {}).get("dev") or [] if d.get("any")]
    return side


def preview(path: str) -> dict:
    """What a saved game shows before its analysis is done: its length and final board ({} if it has none)."""
    game = ColonistGame()
    for m in read_game(path):
        game.feed(m)
    if game.gs is None or game.me is None or not game.gs.get("mapState"):
        return {}
    try:
        return {"turns": _turn(game), "svg": render(game, None), "over": winner(game) is not None}
    except Exception:  # noqa: BLE001  (a board that can't be drawn: the page shows the rest)
        return {"turns": _turn(game)}


def analyse_game(path: str, adv, stop=lambda: False, progress=None) -> dict:
    """Replay one saved game through ``adv`` (an ``Advisor``); the per-position record the page shows."""
    review = Review(adv.move_text, lambda g, acts: adv.after_values(g, acts, adv.sims))
    game, luck = ColonistGame(), Luck()
    positions: list[dict] = []
    shown: dict[int, int] = {}  # turn -> the panel's last win chance on your turn, when the file has it
    sig, last_luck = None, None
    pend = None  # the position whose move the review is waiting to judge: (review's record, index, snapshot, plan)
    prev = None  # the last position's (advisor search record, snapshot), to name the move made from it
    msgs = read_game(path)
    for k, m in enumerate(msgs):
        if stop():
            raise InterruptedError
        if progress and k % 25 == 0:
            progress(k / len(msgs))
        if "advice" in m:
            a = m["advice"]
            if a.get("my_turn") and a.get("win") is not None:
                shown[int(a.get("turn") or 0)] = int(a["win"])
            continue
        if not game.feed(m) or not game.ready or game.me is None:
            continue
        s = _signature(game.gs)
        if s == sig:
            continue
        sig = s
        snap = copy.deepcopy(game)
        before = adv._last
        out = adv.advise(snap)
        last = adv._last if adv._last is not before else None
        judged = len(review.moves)
        review.update(snap, out, last)
        if len(review.moves) > judged and pend is not None:
            _compare(adv, review.moves[-1], *pend[1:], out)
            review.moves[-1]["_g"] = pend[0]["g"]
        if review._pending is not None and (pend is None or review._pending is not pend[0]):
            pend = (review._pending, len(positions), snap, out.get("line"))
        last_luck = luck.update(snap, out)
        if not out.get("ok") or out.get("win") is None:
            continue
        if prev is not None and last is not None and positions:
            a = played_action(prev[0]["g"], last["g"].state())
            if a is not None:
                positions[-1]["played"] = adv.move_text(prev[1], a)
        prev = None if last is None else (last, snap)
        moves = out.get("moves") or []
        try:
            svg = render(snap, moves, out.get("line"))
        except Exception:  # noqa: BLE001  (the position still counts without its map)
            svg = ""
        d = _dice(snap.gs)
        cur = ((snap.gs.get("currentState") or {}).get("currentTurnPlayerColors") or [None])[0]
        positions.append({
            "turn": _turn(snap), "mine": bool(out.get("my_turn")), "win": int(out["win"]),
            "winning": bool(out.get("winning")), "dice": [d[1], d[2]] if d[0] else None,
            "roller": None if cur is None else int(cur) == game.me,
            "moves": [{"text": x["text"], "p": x["p"], **({"win": x["win"]} if "win" in x else {})} for x in moves],
            "line": [x.get("text", "") for x in out.get("line") or []], "svg": svg,
            "hands": hands(snap, out.get("opp")),
        })  # fmt: skip
    w = winner(game)
    result = None if w is None else int(w == game.me)
    mine = [p for p in positions if p["mine"]]
    missed, seen = [], set()
    for i, p in enumerate(positions):
        if p["winning"] and p["mine"] and p["turn"] not in seen:
            seen.add(p["turn"])
            ended = result == 1 and not any(q["turn"] > p["turn"] for q in positions[i:])
            if not ended:
                missed.append({"pos": i, "turn": p["turn"], "line": p["moves"][0]["text"] if p["moves"] else ""})
    low = min(range(len(positions)), key=lambda i: positions[i]["win"]) if mine else None
    swings = []
    for i in range(1, len(positions)):
        a, b = positions[i - 1], positions[i]
        cause = "dice" if b["dice"] and a["dice"] != b["dice"] else ("your move" if a["mine"] else "their move")
        swings.append({"pos": i, "turn": b["turn"], "delta": b["win"] - a["win"], "cause": cause})
    swings = sorted(swings, key=lambda s: -abs(s["delta"]))[:10]
    recheck(adv, review.moves, stop)
    costly = [mv for mv in review.moves if mv["loss"] >= LOSS_SHOWN]
    keep = {id(m) for m in sorted(costly, key=lambda m: -m["loss"])[:15]}
    judged = [{k: v for k, v in mv.items() if k not in ("action", "best_action", "_g") and (k != "svg" or id(mv) in keep
                                                                                      or mv["phase"] in SETUP)}
              for mv in review.moves]  # fmt: skip
    opening = [mv for mv in judged if mv["phase"] in SETUP]
    lost = sum(max(0, mv["loss"]) for mv in opening)
    return {
        "version": VERSION, "file": os.path.basename(path), "result": result, "turns": _turn(game),
        "me": game.me, "positions": positions, "missed": missed, "swings": swings,
        "costly": [mv for mv in sorted(judged, key=lambda m: -m["loss"]) if mv["loss"] >= LOSS_SHOWN][:15],
        "moves_judged": len(review.moves), "judged": judged,
        "decisions": sum(max(0, mv["loss"]) for mv in review.moves),
        "opening": {"moves": opening, "lost": lost, "grade": grade(lost)} if opening else None,
        "deep": DEEP,
        "agreed": sum(m["loss"] < LOSS_SHOWN for m in review.moves),
        "luck": last_luck, "shown": shown,
        "low": None if low is None else {"pos": low, "turn": positions[low]["turn"], "win": positions[low]["win"]},
    }  # fmt: skip


def _compare(adv, rec: dict, i: int, snap: ColonistGame, line: list | None, nxt: dict) -> None:
    """Fill in a judged move: its position, the advisor's plan after it, and (when it differs from the advisor's
    move) the board with both moves, the advisor's ringed in yellow and yours in red."""
    rec["pos"] = i
    if nxt.get("my_turn") and nxt.get("moves"):
        rec["plan_after"] = [nxt["moves"][0]["text"]] + [x.get("text", "") for x in nxt.get("line") or []][1:]
    codec = D.ActionCodec(snap.bmap)
    rec["type"] = move_type(rec["phase"], *(codec.encode(rec[k])["kind"] for k in ("action", "best_action")))
    if rec["action"] != rec["best_action"] and (w := why(snap, codec, rec)) is not None:
        rec["why"] = w
    if rec["phase"] == D.P_SETUP_SETTLE:
        try:
            rec["spot"] = spot(snap, codec.encode(rec["action"])["args"][0])
            rec["best_spot"] = spot(snap, codec.encode(rec["best_action"])["args"][0])
        except (KeyError, IndexError, StopIteration):
            pass
    if rec["loss"] <= 0 and rec["phase"] not in SETUP:
        return
    best, mine = (adv.describe(snap, codec.encode(rec[k]), rec[k]) for k in ("best_action", "action"))
    try:
        rec["svg"] = render(snap, [best], line, played=None if rec["loss"] == 0 else mine)
    except Exception:  # noqa: BLE001
        pass


NET_CHANGE = {"version": "net", "advisor": "new model", "rescan": True,
              "what": "A newer model: its move costs and mistake labels replace the old ones"}  # fmt: skip


def net_id(path: str) -> str:
    """A short fingerprint of a model file, so analyses made with another net are flagged for a rescan."""
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()[:12]
    except OSError:
        return ""


def worth(a: dict, net: str = "") -> list[dict]:
    """The changes since ``a`` was made that are worth a rescan, including a different net than ``net``."""
    v = a.get("version") or 0
    out = [c for c in CHANGES if c["version"] > v and c["rescan"]]
    return out + [NET_CHANGE] if net and a.get("net") and a["net"] != net else out


def net_cards(luck: dict | None) -> float | None:
    """Card luck: cards your tiles over-produced against expected minus theirs (robber-blocked cards count as paid)."""
    you, them = ((luck or {}).get(k, {}).get("card_luck") for k in ("you", "them"))
    return None if you is None or them is None else round(you - them, 1)


def summary(a: dict) -> dict:
    """What the game list needs (not the positions)."""
    pts = [p["win"] for p in a["positions"] if p["mine"]]
    step = max(1, len(a["positions"]) // 60)
    return {k: a[k] for k in ("file", "result", "turns", "low", "missed")} | {
        "spark": [p["win"] for p in a["positions"][::step]], "points": pts,
        "luck": (a.get("luck") or {}).get("dice_win"), "costly": len(a.get("costly") or []),
        "cards": net_cards(a.get("luck")),
        "decisions": a.get("decisions"), "opening": {k: a["opening"][k] for k in ("lost", "grade")} if a.get("opening")
        else None, "judged": len(a.get("judged") or []), "types": types(a), "bands": bands(a), "phases": phases(a),
        "worst": [{k: m.get(k) for k in ("pos", "turn", "loss", "played", "best", "type")}
                  for m in sorted(a.get("judged") or [], key=lambda m: -m["loss"])
                  if m.get("type") and m["loss"] >= LOSS_SHOWN][:6],
        "setup": [{k: m.get(k) for k in ("pos", "turn", "loss", "played", "best")}
                  for m in (a.get("opening") or {}).get("moves") or []
                  if m.get("phase") == SETUP[0] and m.get("pos") is not None],
    }  # fmt: skip


def bands(a: dict) -> dict:
    """How many of your judged moves were best, inaccuracies, mistakes and blunders."""
    out = dict.fromkeys(["best"] + [b for _, b in BANDS], 0)
    for m in a.get("judged") or []:
        out[band(m["loss"])] += 1
    return out


def phases(a: dict) -> dict:
    """Points lost and moves judged in setup and in each third of the game."""
    out = {k: {"moves": 0, "lost": 0} for k in PHASES}
    for m in a.get("judged") or []:
        x = out[game_phase(m, a.get("turns") or 0)]
        x["moves"] += 1
        x["lost"] += max(0, m["loss"])
    return out


def types(a: dict) -> dict | None:
    """Points lost, moves and costly moves by move type (None for analyses from before move types)."""
    js = a.get("judged") or []
    if not any("type" in m for m in js):
        return None
    out: dict[str, dict] = {}
    for m in js:
        t = out.setdefault(m.get("type") or "Other", {"moves": 0, "lost": 0, "costly": 0})
        t["moves"] += 1
        t["lost"] += max(0, m["loss"])
        t["costly"] += m["loss"] >= LOSS_SHOWN
    return out


def calibration(games: list[dict]) -> list[dict]:
    """For each 10-point band of win chance on your turn: positions, games, and how often you won them."""
    rows = []
    for b in range(0, 100, 10):
        n = won = 0
        ids = set()
        for i, g in enumerate(games):
            if g.get("result") is None:
                continue
            for w in g["points"]:
                if b <= w < b + 10 or (b == 90 and w == 100):
                    n, won = n + 1, won + g["result"]
                    ids.add(i)
        rows.append({"band": b, "positions": n, "games": len(ids), "won": round(100 * won / n, 1) if n else None})
    return rows


class Library:
    """The games folder and its analyses: a background thread analyses new games, one at a time."""

    def __init__(self, folder: str, model: str, sims: int = SIMS, advisor=None, busy=lambda: False):
        self.folder, self.model, self.sims, self.busy = folder, model, sims, busy
        self.net = net_id(model)
        self._meta: dict[str, tuple[int, dict]] = {}
        self._loaded: dict[str, tuple[tuple, dict | None]] = {}
        self.cache = os.path.join(folder, ".analysis")
        self._adv = advisor
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.queued: set[str] = set()  # games to redo though they have an analysis (asked for on the page)
        self.status = {"running": False, "done": 0, "total": 0, "current": None, "errors": {}}

    def files(self) -> list[str]:
        return sorted((os.path.basename(f) for f in glob.glob(os.path.join(self.folder, "*.jsonl"))), reverse=True)

    def _cached(self, name: str) -> str:
        return os.path.join(self.cache, name[: -len(".jsonl")] + ".json")

    def load(self, name: str) -> dict | None:
        """The analysis of one game, if it is cached and its game file hasn't changed since (an older version too)."""
        src, out = os.path.join(self.folder, name), self._cached(name)
        if os.path.basename(name) != name or not os.path.exists(out) or not os.path.exists(src):
            return None
        st = os.stat(out)
        stamp = (st.st_mtime_ns, st.st_size, os.path.getsize(src))
        hit = self._loaded.get(name)
        if hit and hit[0] == stamp:
            return hit[1]
        try:
            with open(out, encoding="utf-8") as f:
                a = json.load(f)
        except (OSError, ValueError):
            return None
        a = a if a.get("size") == stamp[2] else None
        self._loaded[name] = (stamp, a)
        return a

    def meta(self, name: str) -> dict:
        """``meta`` of a saved game, kept until its file changes."""
        src = os.path.join(self.folder, name)
        size = os.path.getsize(src) if os.path.exists(src) else -1
        if self._meta.get(name, (None,))[0] != size:
            try:
                self._meta[name] = (size, meta(src))
            except Exception:  # noqa: BLE001  (a file that can't be read just has no name or points)
                self._meta[name] = (size, {})
        return self._meta[name][1]

    def games(self) -> dict:
        rows, waiting = [], []
        for name in self.files():
            a = self.load(name)
            if a is None:
                waiting.append(name)
                rows.append({"file": name, "pending": True, "error": self.status["errors"].get(name)})
            else:
                w = [c["version"] for c in worth(a, self.net)]
                rows.append(
                    summary(a)
                    | self.meta(name)
                    | {"version": a.get("version"), "worth": w, "queued": name in self.queued}
                )
        done = [r for r in rows if not r.get("pending")]
        return {"folder": os.path.abspath(self.folder), "games": rows, "calibration": calibration(done),
                "status": dict(self.status), "waiting": len(waiting), "low": LOW, "sims": self.sims,
                "version": VERSION, "changes": CHANGES + [NET_CHANGE]}  # fmt: skip

    def todo(self) -> list[str]:
        """Games to analyse: new ones (or changed since), and old ones asked to be redone."""
        new = [n for n in self.files() if self.load(n) is None and n not in self.status["errors"]]
        return [n for n in self.files() if n in self.queued or n in new]

    def rescan(self, names: list[str]) -> None:
        """Redo these games' analyses; the old ones stay on show until the new ones are done."""
        names = set(names) & set(self.files())
        for n in names:
            self.status["errors"].pop(n, None)
        self.queued |= names
        self.start()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            todo = self.todo()
            if not todo:
                return
            self._stop.clear()
            self.status.update(running=True, done=0, total=len(todo), current=None)
            self._thread = threading.Thread(target=self._run, args=(todo,), daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()

    def _halt(self) -> bool:
        """Stop requested? While a live game is busy, wait here so the analysis doesn't slow its advice."""
        while self.busy() and not self._stop.is_set():
            self.status["paused"] = True
            time.sleep(1)
        self.status["paused"] = False
        return self._stop.is_set()

    def _advisor(self):
        if self._adv is None:
            from .advisor import Advisor

            self._adv = Advisor(self.model, sims=self.sims)
            self._adv.stop = self._stop.is_set
        return self._adv

    def _run(self, todo: list[str]) -> None:
        tried, todo = set(), list(todo)
        try:
            while todo or (todo := [n for n in self.todo() if n not in tried]):
                name = todo.pop(0)
                tried.add(name)
                self.status["total"] = max(self.status["total"], self.status["done"] + len(todo) + 1)
                if self._stop.is_set():
                    break
                self.status.update(current=name, frac=0.0)
                src = os.path.join(self.folder, name)
                try:
                    size = os.path.getsize(src)
                    a = analyse_game(src, self._advisor(), self._halt, lambda x: self.status.update(frac=round(x, 3)))
                    a["net"] = self.net
                    a.update(size=size, sims=self.sims, made=time.strftime("%Y-%m-%d %H:%M"))
                    os.makedirs(self.cache, exist_ok=True)
                    tmp = self._cached(name) + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(a, f)
                    os.replace(tmp, self._cached(name))
                    self.queued.discard(name)
                except InterruptedError:
                    break
                except Exception as e:  # noqa: BLE001  (one bad file shouldn't stop the rest)
                    if self._stop.is_set():
                        break
                    self.status["errors"][name] = f"{type(e).__name__}: {e}"
                    self.queued.discard(name)
                self.status["done"] += 1
        finally:
            self.status.update(running=False, current=None)


def attach(app, lib: Library) -> None:
    """The analysis page and its data, on the helper's server."""
    from fastapi import Body, HTTPException
    from fastapi.responses import HTMLResponse

    @app.get("/analysis", response_class=HTMLResponse)
    def page():
        with open(PAGE, encoding="utf-8") as f:
            return f.read()

    @app.get("/analysis/games")
    def games():
        lib.start()
        return lib.games()

    @app.get("/analysis/game/{name}")
    def game(name: str):
        a = lib.load(name)
        if a is None:
            raise HTTPException(404, "not analysed yet")
        return a | lib.meta(name) | {"worth": worth(a, lib.net), "queued": name in lib.queued}

    from .drill import Drills

    def _drill_advisor():
        from .advisor import Advisor

        return Advisor(lib.model, sims=lib.sims)

    drills = Drills(_drill_advisor, os.path.join(lib.cache, "practice.json"))

    @app.post("/analysis/drill/new")
    def drill_new(first: bool | None = Body(None, embed=True), seed: int | None = Body(None, embed=True)):
        """A fresh board for opening practice, at your first settlement (or a saved one again, by ``seed``)."""
        return drills.new(first, seed)

    @app.post("/analysis/practice/warm")
    def practice_warm():
        """Deal a spare board and find a spare puzzle in the background, so the first ones are ready at once."""
        drills.warm()
        return {"ok": True}

    @app.get("/analysis/practice/recent")
    def practice_recent():
        """Your last opening boards and puzzles, newest first."""
        return drills.recent()

    @app.post("/analysis/puzzle/new")
    def puzzle_new(replay: str | None = Body(None, embed=True)):
        """A "find the win" puzzle: a new one, or a saved one again (``replay``)."""
        try:
            return drills.puzzle(replay)
        except KeyError:
            raise HTTPException(404, "that puzzle isn't saved any more") from None
        except ValueError as e:
            raise HTTPException(503, str(e)) from None

    @app.post("/analysis/puzzle/{key}/move")
    def puzzle_move(key: str, action: int | None = Body(None, embed=True), reset: bool = Body(False, embed=True)):
        """Play one move of the puzzle (or start it again)."""
        try:
            return drills.puzzle_move(key, action, reset)
        except KeyError:
            raise HTTPException(404, "that puzzle has expired: start a new one") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/analysis/drill/{key}/pick")
    def drill_pick(key: str, corner: int | None = Body(None, embed=True), edge: int | None = Body(None, embed=True)):
        """Rate your settlement (``corner``) or its road (``edge``) on a drill board, then play on."""
        try:
            return drills.pick(key, corner, edge)
        except KeyError:
            raise HTTPException(404, "that board has expired: deal a new one") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/analysis/preview/{name}")
    def preview_(name: str, board: bool = True):
        """A game still waiting for its analysis: who and what it was, and how far the analysis has got."""
        if name not in lib.files():
            raise HTTPException(404, "no such game")
        st, todo = lib.status, lib.todo()
        now = st.get("current") == name
        rest = [n for n in todo if n != st.get("current")]
        out = lib.meta(name) | {
            "file": name, "error": st["errors"].get(name), "now": now, "frac": st.get("frac", 0) if now else 0,
            "queue": rest.index(name) + 1 if name in rest else None, "paused": bool(st.get("paused")),
            "ready": name not in todo and lib.load(name) is not None,
        }  # fmt: skip
        return out | preview(os.path.join(lib.folder, name)) if board else out

    @app.get("/analysis/position/{name}/{i}")
    def position(name: str, i: int):
        """One position and the judged move made from it, for practice."""
        a = lib.load(name)
        if a is None or not 0 <= i < len(a["positions"]):
            raise HTTPException(404, "no such position")
        j = next((m for m in a.get("judged") or [] if m.get("pos") == i), None)
        return {"file": name, "pos": i, "position": a["positions"][i], "judged": j, "turns": a.get("turns")}

    @app.post("/analysis/rescan")
    def rescan(files: list[str] = Body(..., embed=True)):
        lib.rescan(files)
        return {"queued": sorted(lib.queued)}


def open_when_ready(url: str, probe: str | None = None, wait: float = 300.0) -> threading.Thread:
    """Opens ``url`` in the browser, in the background, once ``probe`` (default ``url``) answers: opening it
    while the model still loads shows a connection error until reloaded."""

    def run():
        import urllib.request

        end = time.time() + wait
        while time.time() < end:
            try:
                urllib.request.urlopen(probe or url, timeout=2).close()
                break
            except OSError:
                time.sleep(0.5)
        webbrowser.open(url)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def main(argv=None) -> None:
    import uvicorn
    from fastapi import FastAPI

    from .advisor import DEFAULT_MODEL
    from .server import games_folder

    ap = argparse.ArgumentParser(prog="python -m catan1v1.colonist.analyse")
    ap.add_argument("folder", nargs="?", default=games_folder())
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--sims", type=int, default=SIMS, help="search per position (more is slower and stronger)")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    app = FastAPI()
    lib = Library(a.folder, a.model, a.sims)
    attach(app, lib)
    url = f"http://127.0.0.1:{a.port}/analysis"
    print(f"game analysis for {os.path.abspath(a.folder)}: {url}")
    if not a.no_browser:
        open_when_ready(url)
    try:
        uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning", access_log=False)
    finally:
        lib.stop()


if __name__ == "__main__":
    main()
