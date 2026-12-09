"""Severity voting table used by the on-call queue."""

from __future__ import annotations

import struct

_MAGIC = b"S20V"
_MIN_KEEP = 6
_LEVELS = 4


def fit(samples):
    if not samples:
        raise ValueError("samples are required")
    tally = {}
    for item in samples:
        level = int(item["y"])
        for raw in item["signals"]:
            code = int(raw)
            cell = tally.get(code)
            if cell is None:
                cell = {}
                tally[code] = cell
            cell[level] = cell.get(level, 0) + 1
    span = max(tally) + 1 if tally else 0
    limit = span // 8
    if limit < _MIN_KEEP:
        limit = _MIN_KEEP
    ranked = sorted(tally, key=lambda code: (-sum(tally[code].values()), code))[:limit]
    codes = []
    votes = []
    for code in sorted(ranked):
        cell = tally[code]
        level = max(sorted(cell), key=lambda key: cell[key])
        codes.append(code)
        votes.append(level)
    return {"codes": codes, "votes": votes}


def score(model, queries):
    table = dict(zip(model["codes"], model["votes"]))
    out = []
    for query in queries:
        tally = {}
        for raw in query["signals"]:
            level = table.get(int(raw))
            if level is None:
                continue
            tally[level] = tally.get(level, 0) + 1
        if not tally:
            out.append(0.0)
            continue
        level = max(sorted(tally), key=lambda key: tally[key])
        out.append((level - 1) / 3.0)
    return out


def serialize(model):
    codes = model["codes"]
    votes = model["votes"]
    parts = [_MAGIC, struct.pack("<H", len(codes))]
    for index, code in enumerate(codes):
        parts.append(struct.pack("<HB", code, votes[index]))
    return b"".join(parts)


def deserialize(data):
    if len(data) < 6 or data[:4] != _MAGIC:
        raise ValueError("bad payload header")
    (count,) = struct.unpack("<H", data[4:6])
    if len(data) != 6 + count * 3:
        raise ValueError("bad payload length")
    codes = []
    votes = []
    cursor = 6
    for _ in range(count):
        code, vote = struct.unpack("<HB", data[cursor:cursor + 3])
        codes.append(code)
        votes.append(vote)
        cursor += 3
    return {"codes": codes, "votes": votes}
