"""Public acceptance tests for sec20-incident-severity-accuracy."""

from __future__ import annotations

import random
from sevacc import deserialize, fit, score, serialize  # noqa: E402

QUALITY_MIN = 0.92
SIZE_MAX = 140


def make_workload(seed, count=320, probes=240, catalog=480, hot_div=20,
                  shared=40, pos_rate=0.5, contamination=0.0, shuffle=False):
    rng = random.Random(seed)
    order = list(range(catalog))
    rng.shuffle(order)
    pool = catalog // hot_div
    if pool < 4:
        pool = 4
    per = pool // 4
    if per < 2:
        per = 2
    pools = [order[i * per:(i + 1) * per] for i in range(4)]
    head = 4 * per
    shared_ids = order[head:head + shared]
    rest = order[head + shared:]

    def draw(level):
        feats = {rng.choice(pools[level])}
        if rng.random() < 0.3:
            feats.add(rng.choice(pools[level]))
        if rng.random() < 0.25:
            feats.add(rng.choice(shared_ids))
        if rest and rng.random() < 0.02:
            feats.add(rng.choice(rest))
        return sorted(feats)

    samples = []
    for _ in range(count):
        level = rng.randrange(4)
        samples.append({"signals": draw(level), "y": level + 1})
    queries = []
    truth = []
    for _ in range(probes):
        level = rng.randrange(4)
        queries.append({"signals": draw(level), "family": level})
        truth.append(level + 1)
    if shuffle:
        rng.shuffle(samples)
        order_idx = list(range(probes))
        rng.shuffle(order_idx)
        queries = [queries[i] for i in order_idx]
        truth = [truth[i] for i in order_idx]
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, families=None):
    total = 0
    loss = 0.0
    for pred, actual in zip(preds, truth):
        got = int(round(float(pred) * 3.0)) + 1
        if got < 1:
            got = 1
        if got > 4:
            got = 4
        total += 1
        loss += abs(got - int(actual))
    if not total:
        return 0.0
    return max(0.0, 1.0 - loss / (3.0 * total))


def check_output(preds, queries):
    assert len(preds) == len(queries)
    for pred in preds:
        assert 0.0 <= float(pred) <= 1.0


def measure(seed, **options):
    workload = make_workload(seed, **options)
    model = fit(workload["samples"])
    payload = serialize(model)
    restored = deserialize(payload)
    preds = score(restored, workload["queries"])
    check_output(preds, workload["queries"])
    families = [item.get("family", 0) for item in workload["queries"]]
    quality = quality_of(preds, workload["truth"], families)
    return quality, len(payload), payload, restored, workload


def assert_balanced(seed, **options):
    quality, size, _, _, _ = measure(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %s" % (quality, QUALITY_MIN)
    assert size <= SIZE_MAX, "size %s above %s" % (size, SIZE_MAX)


def test_small_scale_correctness():
    assert_balanced(seed=392155, count=340, probes=260, catalog=480)


def test_repeatable_output():
    first = measure(seed=392205, count=380, probes=240, catalog=520)
    second = measure(seed=392205, count=380, probes=240, catalog=520)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
    assert_balanced(seed=392206, count=380, probes=240, catalog=520)


def test_boundary_sample_count():
    assert_balanced(seed=392157, count=260, probes=220, catalog=560)


def test_tradeoff_under_load():
    assert_balanced(seed=392158, count=640, probes=320, catalog=600)


def test_roundtrip_preserves_scores():
    workload = make_workload(seed=392159, count=360, probes=260, catalog=500)
    model = fit(workload["samples"])
    payload = serialize(model)
    first = score(deserialize(payload), workload["queries"])
    second = score(deserialize(payload), workload["queries"])
    assert first == second
    check_output(first, workload["queries"])
    families = [item.get("family", 0) for item in workload["queries"]]
    quality = quality_of(first, workload["truth"], families)
    assert quality >= QUALITY_MIN
    assert len(payload) <= SIZE_MAX
