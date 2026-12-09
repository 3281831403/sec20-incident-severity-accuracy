"""Severity voting table used by the on-call queue.

The model is a compact ``signal code -> severity level`` table.  The queue
workload mixes three kinds of signals:

* level-specific pool signals -- every training sighting of such a code carries
  the same label and the code is seen often; these are the reliable voters;
* shared signals -- the same code shows up under every severity level, so its
  majority vote is noise and it only biases ties toward the wrong level;
* rare noise signals -- seen once or twice, with no usable evidence.

``fit`` therefore keeps only perfectly label-pure, sufficiently supported
codes (strongest evidence first) and trims the tail to the 140-byte payload
budget.  ``serialize``/``deserialize`` use a dense binary layout: a 5-byte
header, sorted codes as unsigned LEB128 deltas, and one 2-bit vote per code
(levels 1..4 stored as 0..3).  ``score`` is the plurality vote over the
recovered table; a query with no known signal gets the neutral middle value.
"""

from __future__ import annotations

_MAGIC = b"S20V"
_LEVELS = 4
_SIZE_BUDGET = 140
_MIN_SUPPORT = 2
_MIN_KEEP = 6
_MAX_COUNT = 255
_UNKNOWN_PRED = 0.5  # no table hit: neutral middle severity (maps to level 3)


def _varint(value):
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _read_varint(data, pos):
    value = 0
    shift = 0
    while True:
        if pos >= len(data):
            raise ValueError("truncated varint")
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7
        if shift > 28:
            raise ValueError("varint too long")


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

    # One evidence record per code: (majority count, total sightings, code,
    # majority level).  For a level-pool code majority count == total.
    evidence = []
    for code, cell in tally.items():
        total = sum(cell.values())
        level = max(sorted(cell), key=lambda key: cell[key])
        evidence.append((cell[level], total, code, level))

    pure = [
        row for row in evidence
        if row[0] == row[1] and row[0] >= _MIN_SUPPORT
    ]
    pure.sort(key=lambda row: (-row[0], row[2]))

    keep = list(pure)
    if len(keep) < _MIN_KEEP:
        # Degenerate/sparse input: never hand back an empty table while there
        # is data.  Relax the purity gate and take the strongest codes first.
        have = {row[2] for row in keep}
        relaxed = sorted(
            evidence,
            key=lambda row: (-row[0], -(row[0] / row[1]), row[2]),
        )
        for row in relaxed:
            if row[2] in have:
                continue
            keep.append(row)
            have.add(row[2])
            if len(keep) >= _MIN_KEEP:
                break

    if len(keep) > _MAX_COUNT:
        keep = keep[:_MAX_COUNT]

    model = _build(keep)
    # Drop the least-evidenced tail until the real serialized payload fits.
    while len(model["codes"]) > 1 and len(serialize(model)) > _SIZE_BUDGET:
        keep.pop()
        model = _build(keep)
    return model


def _build(keep):
    votes_by_code = {row[2]: row[3] for row in keep}
    codes = sorted(votes_by_code)
    return {"codes": codes, "votes": [votes_by_code[code] for code in codes]}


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
            # No known signal in this queue item: sit on the middle severity
            # instead of defaulting to the lowest level (which would bias the
            # distance score and the handoff record).
            out.append(_UNKNOWN_PRED)
            continue
        level = max(sorted(tally), key=lambda key: tally[key])
        out.append((level - 1) / 3.0)
    return out


def serialize(model):
    codes = [int(code) for code in model["codes"]]
    votes = [int(vote) for vote in model["votes"]]
    if len(codes) > _MAX_COUNT:
        raise ValueError("too many codes")
    if len(codes) != len(votes):
        raise ValueError("codes/votes length mismatch")

    parts = [_MAGIC, bytes((len(codes),))]
    previous = 0
    for code in codes:
        if code < previous:
            raise ValueError("codes must be sorted ascending")
        parts.append(_varint(code - previous))
        previous = code

    packed = bytearray((len(votes) + 3) // 4)
    for index, vote in enumerate(votes):
        if not 1 <= vote <= _LEVELS:
            raise ValueError("vote out of range")
        packed[index // 4] |= ((vote - 1) & 0x3) << ((index % 4) * 2)
    parts.append(bytes(packed))
    return b"".join(parts)


def deserialize(data):
    if not isinstance(data, (bytes, bytearray)) or len(data) < 5:
        raise ValueError("bad payload header")
    if bytes(data[:4]) != _MAGIC:
        raise ValueError("bad payload header")

    count = data[4]
    pos = 5
    codes = []
    previous = 0
    for _ in range(count):
        delta, pos = _read_varint(data, pos)
        previous += delta
        codes.append(previous)

    vote_bytes = (count + 3) // 4
    if len(data) != pos + vote_bytes:
        raise ValueError("bad payload length")

    votes = []
    for index in range(count):
        byte = data[pos + index // 4]
        votes.append(((byte >> ((index % 4) * 2)) & 0x3) + 1)
    return {"codes": codes, "votes": votes}
