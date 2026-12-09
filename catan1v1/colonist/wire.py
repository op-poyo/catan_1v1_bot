"""Decode Colonist.io WebSocket frames: a small header with a channel name, then a MessagePack body."""

from __future__ import annotations

import msgpack

GAME_TYPES = {4, 28, 30, 31, 91}


def decode(frame: bytes):
    b = bytes(frame)
    if b and b[0] in (2, 3, 4) and len(b) > 3:
        b = b[3 + b[2] :]
    try:
        return msgpack.unpackb(b, raw=False, strict_map_key=False)
    except Exception:
        return None


def game_message(frame: bytes) -> dict | None:
    """The decoded message if it is game traffic we use, else None (drops session/auth traffic)."""
    m = decode(frame)
    if isinstance(m, dict) and isinstance(m.get("data"), dict) and m["data"].get("type") in GAME_TYPES:
        return m
    return None
