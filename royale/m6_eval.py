"""Compare visible bar boxes. A hit is NOT proof of correct unit identity."""

import json
from collections import Counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .bars import _matched_strips, _measure
from .evaluation import restore
from .m6_data import close, native_box, scaled, union
from .m6_native import find_bars, fit, masks
from .m6_sample import OUT, RUNS, read, records, write


def match(refs, preds):
    if not refs or not preds:
        return {}
    cost = np.full((len(refs), len(preds)), 1e6)
    for i, ref in enumerate(refs):
        for j, pred in enumerate(preds):
            if pred.get("enemy", ref["enemy"]) != ref["enemy"] or not close(
                ref["box"], pred["box"]
            ):
                continue
            cost[i, j] = sum(abs(a - b) for a, b in zip(ref["box"], pred["box"]))
    return {
        int(i): int(j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 1e6
    }


def oracle(rgb, ref, bar):
    x, y, r, b = bar["box"]
    team = bar["enemy"]
    yy = (y + b) // 2
    _, fill, empty = masks(rgb[yy - 2 : yy + 2, x:r], team)
    hp = fit(fill, empty)
    l, t, u, v = (
        round(a * s) for a, s in zip((x, y, r, b), (368 / 720, 652 / 1280) * 2)
    )
    low = (
        _measure(ref[t:v, l:u], team, flashes=True)
        if v - t >= 2 and u - l >= 4
        else None
    )
    return hp, low[0] if low else None


def labels():
    result = []
    for group in range(2):
        result.extend(read(OUT / f"blind{group}" / "labels.jsonl"))
    if sorted(s["id"] for s in result) != list(range(200)):
        raise ValueError("Missing or duplicate frame")
    for s in result:
        for bar in s["bars"]:
            l, t, r, b = bar["box"]
            if not (
                0 <= l < r <= 720
                and 0 <= t < b <= 1280
                and isinstance(bar["enemy"], bool)
                and (bar["hp"] is None or 0 <= bar["hp"] <= 1)
            ):
                raise ValueError(bar)
    return {s["id"]: s["bars"] for s in result}


def diagnostics():
    truth = labels()
    games = {}
    summary = []
    samples = read(OUT / "sample.jsonl")
    if [r["id"] for r in samples] != list(range(200)) or len(
        {(r["game"], r["frame_id"]) for r in samples}
    ) != 200:
        raise ValueError("Unexpected sample manifest")
    for s in samples:
        game = s["game"]
        if game not in games:
            games[game] = {r["frame_id"]: r for r in records(game)}
        row = games[game][s["frame_id"]]
        rgb = cv2.imread(str(RUNS / game / row["native_image"]), cv2.IMREAD_COLOR_RGB)
        ref = cv2.resize(rgb, (368, 652), interpolation=cv2.INTER_AREA)
        readings = {}
        assigned = [
            {
                "box": native_box(box),
                "enemy": bool(side),
                "hp": readings[side, box][0],
                "unit": src,
            }
            for _, src, box, side, _ in _matched_strips(
                ref, restore(row["state"]), readings=readings
            )
        ]
        boxes = scaled(ref)
        low = union(assigned, [b for b in boxes if b["hp"] is not None])
        native = find_bars(rgb)
        bars = truth[s["id"]]
        methods = {
            "assigned": assigned,
            "readable": low,
            "located": union(low, boxes),
            "native": native,
            "combined": union(low, native),
        }
        summary.append(
            dict(
                **s,
                bars=bars,
                methods=methods,
                oracle=[oracle(rgb, ref, b) for b in bars],
            )
        )
    write(OUT / "diag.jsonl", summary)
    return summary


def score(rows):
    counts = Counter()
    misses = Counter()
    errors = {}
    for row in rows:
        bars = row["bars"]
        counts["truth"] += len(bars)
        hit = {}
        for kind, preds in row["methods"].items():
            hits = match(bars, preds)
            hit[kind] = set(hits)
            counts[kind + "_tp"] += len(hits)
            counts[kind + "_n"] += len(preds)
            for i, j in hits.items():
                if bars[i]["hp"] is not None and preds[j].get("hp") is not None:
                    errors.setdefault(kind, []).append(
                        abs(bars[i]["hp"] - preds[j]["hp"])
                    )
        for i, bar in enumerate(bars):
            misses[
                next(
                    (k for k in ("assigned", "readable", "located") if i in hit[k]),
                    "missing",
                )
            ] += 1
            for method, value in zip(("oracle_native", "oracle_low"), row["oracle"][i]):
                if value is not None and bar["hp"] is not None:
                    errors.setdefault(method, []).append(abs(value - bar["hp"]))
    return {
        "counts": counts,
        "stages": misses,
        "mae": {k: [len(v), round(float(np.mean(v)), 4)] for k, v in errors.items()},
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    results = diagnostics()
    print(json.dumps(score(results), indent=2))
