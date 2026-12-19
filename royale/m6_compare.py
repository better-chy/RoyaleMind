"""Score predictions against reserved M6 development frames, without live action."""

import argparse
import json

import cv2
import numpy as np

from .bars import _matched_strips
from .evaluation import restore
from .m6_data import union
from .m6_eval import match, score
from .m6_native import fit, masks
from .m6_sample import OUT, RUNS, read, records


def read_crop(rgb, box):
    """Use native colour evidence only. Never infer a team or HP from the reference."""
    l, t, r, b = box
    y = (t + b) // 2
    if not (
        0 <= l < r <= 720 and 10 <= y < 1270 and 12 <= r - l <= 70 and 5 <= b - t <= 16
    ):
        return None
    patch = rgb[y - 5 : y + 5, l:r]
    choices = []
    for enemy in (False, True):
        edge, lit, dark = masks(patch, enemy)
        inside = slice(3, 7)
        hp = fit(lit[inside], dark[inside])
        if hp is None:
            continue
        border = np.count_nonzero(edge[[0, 1, -2, -1]]) / (4 * (r - l))
        if border >= 0.2:
            choices.append({"box": box, "enemy": enemy, "hp": hp})
    return choices[0] if len(choices) == 1 else None


def attach(candidates, state):
    by_box = {}
    for item in candidates:
        box = tuple(
            round(n * k) for n, k in zip(item["box"], (368 / 720, 652 / 1280) * 2)
        )
        by_box[item["enemy"], box] = item
    measured = {key: (item["hp"], 1.0) for key, item in by_box.items()}
    return [
        dict(by_box[side, box], unit=source)
        for _, source, box, side, _ in _matched_strips(None, state, measured=measured)
    ]


def compare(name, threshold=0.25):
    rows = read(OUT / "diag.jsonl")
    preds = read(OUT / (name + ".jsonl"))
    if [p["id"] for p in preds] != [row["id"] for row in rows] or len(preds) != 200:
        raise ValueError("Prediction manifest mismatch")
    games = {}
    for row, pred in zip(rows, preds):
        game = row["game"]
        if game not in games:
            games[game] = {v["frame_id"]: v for v in records(game)}
        state = restore(games[game][row["frame_id"]]["state"])
        boxes = [
            {"box": d["box"]}
            for d in pred["detections"]
            if d["cls"] == 0 and d["conf"] >= threshold
        ]
        rgb = cv2.imread(
            str(RUNS / row["game"] / f"native/{row['frame_id']:06d}.png"),
            cv2.IMREAD_COLOR_RGB,
        )
        measured = [
            v for item in boxes if (v := read_crop(rgb, item["box"])) is not None
        ]
        metrics = row["methods"]
        metrics.update(
            model_boxes=boxes,
            model_rgb=measured,
            model_attached=attach(measured, state),
            fused=union(metrics["readable"], measured),
        )
    report = score(rows)
    for enemy, title in [(True, "enemy"), (False, "ally")]:
        report[title] = {
            "truth": sum(b["enemy"] == enemy for r in rows for b in r["bars"])
        }
        for key in ("assigned", "model_rgb", "model_attached"):
            report[title][key] = sum(
                row["bars"][i]["enemy"] == enemy
                for row in rows
                for i in match(row["bars"], row["methods"][key])
            )
    report["threshold"] = threshold
    report["model"] = name
    report["p50_p95_inference_ms"] = (
        np.percentile([p["speed"]["inference"] for p in preds], [50, 95])
        .round(2)
        .tolist()
    )
    report["paired_native_low_mae"] = paired(rows)
    (OUT / (name + "_score.json")).write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
    return report


def paired(rows):
    common = [
        (abs(bar["hp"] - a), abs(bar["hp"] - b))
        for row in rows
        for bar, (a, b) in zip(row["bars"], row["oracle"])
        if a is not None and b is not None and bar["hp"] is not None
    ]
    return (
        [len(common), *np.mean(common, axis=0).round(5).tolist()]
        if common
        else [0, None, None]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["yolo11s", "yolo26s"])
    print(json.dumps(compare(parser.parse_args().model), indent=2))
