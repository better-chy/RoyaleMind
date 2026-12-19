"""Check directly observed HP against a labelled subset of replay frames.

One JSONL row per frame: game, frame_id, units. Each unit has index into
state.vision.units, visible, optional hp ratio and optional box [l,t,r,b]
in 368x652 pixels. --events selects live indices instead of m5_frames.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2

from .bars import _matched_strips
from .evaluation import restore
from .m5_frames import ROOT


def same_bar(box, label):
    # One tile is about 17 x 14 px. Keep tolerance below half a tile.
    x, y, r, b = box
    l2, t2, r2, b2 = label
    return abs(x+r-l2-r2) <= 12 and abs(y+b-t2-b2) <= 6


def evaluate(labels, events=False):
    wanted = defaultdict(dict)
    for row in labels:
        refs = wanted[row["game"]].setdefault(row["frame_id"], {})
        for u in row["units"]:
            if u["index"] in refs:
                raise ValueError("Duplicate unit label")
            refs[u["index"]] = u
    visible = total = observed = detected = boxed = correct = 0
    errors = []
    for game, frames in wanted.items():
        source = ROOT / game / "events.jsonl" if events else ROOT / "m5_frames" / (game+".jsonl")
        for row in map(json.loads, source.read_text(encoding="utf8").splitlines()):
            fid = row["frame_id"]
            if fid not in frames:
                continue
            state = restore(row["state"])
            rgb = cv2.imread(str(ROOT / game / "frames" / f"{fid:06}.png"), cv2.IMREAD_COLOR_RGB)
            if rgb is None or rgb.shape != (652, 368, 3):
                raise ValueError(f"Missing reference image {game}/{fid}")
            readings = {}
            matches = {src: (box, readings[side, box][0])
                       for _, src, box, side, _ in _matched_strips(rgb, state, readings=readings)}
            for index, ref in frames.pop(fid).items():
                if not state.vision.units[index].enemy:
                    raise ValueError(f"Label is not an enemy at {game}/{fid}/{index}, check --events")
                total += 1
                visible += ref["visible"]
                if index not in matches:
                    continue
                observed += 1
                box, hp = matches[index]
                if ref["visible"]:
                    detected += 1
                    if ref.get("hp") is not None:
                        errors.append(abs(hp-ref["hp"]))
                    if ref.get("box"):
                        boxed += 1
                        correct += same_bar(box, ref["box"])
        if frames:
            raise ValueError(f"Frames not found in {game}: {list(frames)}")
    return {
        "units": total, "visible": visible, "observed": observed, "detected": detected,
        "recall": detected / visible if visible else None,
        "visibility_precision": detected / observed if observed else None,
        "matched_boxes": correct, "assessed_boxes": boxed,
        "association_precision": correct / observed if observed and boxed == detected else None,
        "hp_mae": sum(errors)/len(errors) if errors else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--events", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(map(json.loads, args.labels.read_text(encoding="utf-8-sig").splitlines()),
                              args.events), indent=2))
