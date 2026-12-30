"""A small SVG of the Colonist board with the suggested move highlighted."""

from __future__ import annotations

import math

from .state import ColonistGame, _hex_xy

TILE_FILL = {0: "#d9c78f", 1: "#2e7d32", 2: "#c8552b", 3: "#9ccc65", 4: "#f2c230", 5: "#9e9e9e"}
PLAYER = {1: "#d32f2f", 2: "#1e63d6", 3: "#f57c00", 4: "#fafafa", 5: "#388e3c", 6: "#7b1fa2"}
S = 22.0
TILE_NAME = {1: "wood", 2: "brick", 3: "wool", 4: "grain", 5: "ore"}
PLAYED = "#e53935"  # ring of the move actually made, next to the advisor's (yellow)


def _corner_xy(c: dict) -> tuple[float, float]:
    x, y = _hex_xy(c["x"], c["y"])
    return x * S, (y - 1 if c["z"] == 0 else y + 1) * S


def _plan(board: dict, corners: dict, line: list[dict]) -> list[str]:
    """The search's planned builds as dashed ghost pieces, numbered in order."""
    out = []
    for i, m in enumerate(line, 1):
        if "edge" in m:
            a, b = board["edge_nodes"][m["edge"]]
            (x1, y1), (x2, y2) = _corner_xy(corners[str(a)]), _corner_xy(corners[str(b)])
            x, y = (x1 + x2) / 2, (y1 + y2) / 2
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#80deea" '
                       f'stroke-width="4" stroke-dasharray="3 3" stroke-linecap="round"/>')  # fmt: skip
        elif "corner" in m:
            x, y = _corner_xy(corners[str(m["corner"])])
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="8" fill="none" stroke="#80deea" stroke-width="2.5" '
                       f'stroke-dasharray="3 2"/>')  # fmt: skip
        else:
            continue
        out.append(f'<text x="{x + 7:.1f}" y="{y - 6:.1f}" font-size="10" font-weight="bold" fill="#e0f7fa" '
                   f'stroke="#004d40" stroke-width="0.6">{i}</text>')  # fmt: skip
    return out


def _ghost(board: dict, corners: dict, tiles: dict, m: dict, col: str, ring: str = "#ffeb3b") -> list[str]:
    """One suggested move as a translucent piece in the mover's colour, ringed (in yellow)."""
    out = []
    if "edge" in m:
        a, b = board["edge_nodes"][m["edge"]]
        (x1, y1), (x2, y2) = _corner_xy(corners[str(a)]), _corner_xy(corners[str(b)])
        seg = f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke-linecap="round"'
        out.append(f'<line {seg} stroke="{ring}" stroke-width="8"/>')
        out.append(f'<line {seg} stroke="{col}" stroke-width="4" opacity="0.75"/>')
    elif "corner" in m:
        x, y = _corner_xy(corners[str(m["corner"])])
        r = 6 if m.get("kind") == "build_city" else 4.5
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="none" stroke="{ring}" stroke-width="3"/>')
        out.append(f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" fill="{col}" '
                   f'opacity="0.7" stroke="#000" stroke-dasharray="2 1"/>')  # fmt: skip
    elif "tile" in m:
        h = tiles[str(m["tile"])]
        cx, cy = (v * S for v in _hex_xy(h["x"], h["y"]))
        out.append(_hexagon(cx, cy, f'fill="none" stroke="{ring}" stroke-width="3"'))
        out.append(f'<circle cx="{cx:.1f}" cy="{cy - 10:.1f}" r="5" fill="#111" opacity="0.6" stroke="{ring}"/>')
    return out


def _pips(n: int | None) -> int:
    return 6 - abs(7 - n) if n else 0


def _touches(tile: dict, x: float, y: float) -> bool:
    cx, cy = (v * S for v in _hex_xy(tile["x"], tile["y"]))
    return abs(math.hypot(cx - x, cy - y) - S) < 1


def _hexagon(cx: float, cy: float, attrs: str) -> str:
    pts = " ".join(f"{cx + S * math.cos(math.radians(a)):.1f},{cy + S * math.sin(math.radians(a)):.1f}"
                   for a in range(-90, 270, 60))  # fmt: skip
    return f'<polygon points="{pts}" {attrs}/>'


def render(
    game: ColonistGame,
    moves: list[dict] | dict | None,
    line: list[dict] | None = None,
    extra: list[tuple[int, dict, int]] | None = None,
    played: dict | None = None,
    spots: list[int] | None = None,
    edges: list[int] | None = None,
) -> str:
    """The board, with each suggested move as a ghost in its own ``<g class="ghost" data-i=…>``: the first
    is shown, the panel shows the others when their row is clicked. ``line`` (the first move's plan) is
    drawn in the first group. ``extra``: more hidden ghosts as (index, move, player colour), e.g. build options.
    ``played``: the move actually made, always shown, ringed in red (to compare with the first suggestion).
    ``spots``: corners drawn as clickable dots."""
    if isinstance(moves, dict):
        moves = [moves]
    moves = moves or []
    ms = game.gs["mapState"]
    corners, tiles = ms["tileCornerStates"], ms["tileHexStates"]
    out = []
    for h in tiles.values():
        cx, cy = (v * S for v in _hex_xy(h["x"], h["y"]))
        out.append(_hexagon(cx, cy, f'fill="{TILE_FILL[h["type"]]}" stroke="#5d4a2a"'))
        if h["type"]:
            red = h["diceNumber"] in (6, 8)
            fill = "#b71c1c" if red else "#222"
            out.append(
                f'<text x="{cx:.1f}" y="{cy + 4:.1f}" font-size="11" text-anchor="middle" '
                f'font-weight="bold" fill="{fill}">{h["diceNumber"]}</text>'
            )
            n = _pips(h["diceNumber"])
            for k in range(n):
                out.append(
                    f'<circle cx="{cx + 2.6 * (k - (n - 1) / 2):.1f}" cy="{cy + 9:.1f}" r="0.95" fill="{fill}"/>'
                )
    if game.gs["mechanicRobberState"].get("locationTileIndex") is not None:
        h = tiles[str(game.gs["mechanicRobberState"]["locationTileIndex"])]
        cx, cy = (v * S for v in _hex_xy(h["x"], h["y"]))
        out.append(f'<circle cx="{cx:.1f}" cy="{cy - 10:.1f}" r="4" fill="#111"/>')
    board = game.board()
    for j, (a, b) in enumerate(board["edge_nodes"]):
        e = ms["tileEdgeStates"][str(j)]
        if e.get("owner") is None:
            continue
        (x1, y1), (x2, y2) = _corner_xy(corners[str(a)]), _corner_xy(corners[str(b)])
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                   f'stroke="{PLAYER.get(e["owner"], "#000")}" stroke-width="4" stroke-linecap="round"/>')  # fmt: skip
    for c in corners.values():
        x, y = _corner_xy(c)
        if c.get("owner") is not None and c.get("buildingType"):
            r = 6 if c["buildingType"] == 2 else 4.5
            out.append(f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}" '
                       f'fill="{PLAYER.get(c["owner"], "#000")}" stroke="#000"/>')  # fmt: skip
    col = PLAYER.get(game.turn_col if game.turn_col is not None else game.me, "#fff")
    for i, m in enumerate(moves):
        plan = m["line"] if m.get("line") else (line or [] if i == 0 else [])  # a setup move's own pairing
        g = _plan(board, corners, plan) + _ghost(board, corners, tiles, m, col)
        hide = "" if i == 0 else ' style="display:none"'
        out.append(f'<g class="ghost" data-i="{i}"{hide}>' + "".join(g) + "</g>")
    if played is not None:
        out.append('<g class="played">' + "".join(_ghost(board, corners, tiles, played, col, PLAYED)) + "</g>")
    for i, m, c in extra or []:
        g = _ghost(board, corners, tiles, m, PLAYER.get(c, "#fff"))
        out.append(f'<g class="ghost" data-i="{i}" style="display:none">' + "".join(g) + "</g>")
    for c in spots or []:  # corners to pick from (opening drills)
        x, y = _corner_xy(corners[str(c)])
        near = sorted(
            (t for t in tiles.values() if t["type"] and _touches(t, x, y)), key=lambda t: -_pips(t["diceNumber"])
        )
        pips, desc = (
            sum(_pips(t["diceNumber"]) for t in near),
            ", ".join(f"{t['diceNumber']} {TILE_NAME[t['type']]}" for t in near),
        )
        out.append(
            f'<circle class="spot" data-c="{c}" data-p="{pips}" data-t="{desc}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
        )
    for j in edges or []:  # roads to pick from (opening drills)
        a, b = board["edge_nodes"][j]
        (x1, y1), (x2, y2) = _corner_xy(corners[str(a)]), _corner_xy(corners[str(b)])
        out.append(f'<line class="espot" data-e="{j}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-130 -125 260 250" width="260" height="250">'
            + "".join(out) + "</svg>")  # fmt: skip
