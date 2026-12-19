"""Measure warm M6 inference on the 200 historical development frames."""

import argparse
import json

import cv2
import numpy as np

from .m6_detector import Detector
from .m6_detector import predict as predict  # Keep the original profiling entry point.
from .m6_sample import OUT, RUNS, development, native_rgb, records, write
from .m6_train import setup
from .m6_trt import MODELS


def frames():
    game = None
    for row in development():
        if game != row["game"]:
            game = row["game"]
            events = {e["frame_id"]: e for e in records(game)}
        rgb = native_rgb(RUNS, game, events[row["frame_id"]])
        yield cv2.cvtColor(rgb[64:1024], cv2.COLOR_RGB2BGR)


def benchmark(tag, repeats, engines=None):
    if repeats < 1 or not tag.replace("_", "").isalnum():
        raise ValueError("Use a positive repeat count and a simple output tag")
    dest = OUT / "bench" / tag
    dest.mkdir(parents=True, exist_ok=False)
    images = list(frames())
    yolo, torch = setup()
    models = {}
    for name in MODELS:
        models[name] = Detector(name, yolo, torch)
        if engines is not None:
            # Keep pairs adjacent and reverse the order each round. Never time a fallback.
            models[name + "_trt"] = Detector(name, yolo, torch, engines, strict=True)
    for detector in models.values():
        for image in images[:20]:
            detector(image)
        if not detector.trt and detector.model.predictor.model.fp16:
            raise RuntimeError("Expected FP32")
    summary = []
    for run in range(1, repeats + 1):
        for name in (models if run % 2 else reversed(models)):
            rows = [dict(id=i, **models[name](im)) for i, im in enumerate(images)]
            write(dest / f"{name}_{run}.jsonl", rows)
            stats = {
                key: np.percentile([r["speed"][key] for r in rows], [50, 95]).tolist()
                for key in ("inference", "wall_ms")
            }
            summary.append(dict(run=run, model=name, **stats))
            print(json.dumps(summary[-1]), flush=True)
    write(dest / "summary.jsonl", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", help="New directory name under runs/m6/bench")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--engines", help="Also measure TRT engines from this directory")
    args = parser.parse_args()
    benchmark(args.tag, args.repeats, args.engines)
