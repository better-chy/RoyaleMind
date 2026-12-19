"""Measure warm M6 PyTorch inference on the 200 historical development frames."""

import argparse
import json
from time import perf_counter_ns

import cv2
import numpy as np

from .m6_sample import DEV, OUT, RUNS, read, write
from .m6_train import setup


def frames():
    sample = read(OUT / "sample.jsonl")
    if len(sample) != 200 or [s["game"].split("-")[-1] for s in sample] != [
        game for game in DEV for _ in range(25)
    ]:
        raise ValueError("Expected the original M6 development manifest")
    for i, row in enumerate(sample):
        path = RUNS / row["game"] / f"native/{row['frame_id']:06d}.png"
        image = cv2.imread(str(path))
        if row["id"] != i or image is None or image.shape != (1280, 720, 3):
            raise ValueError(f"Invalid sample {i} at {path}")
        yield image[64:1024]


def predict(model, image, torch):
    torch.cuda.synchronize(0)
    start = perf_counter_ns()
    result = model.predict(
        image, device=0, imgsz=960, rect=False, conf=0.1, verbose=False, half=False
    )[0]
    data = result.boxes.data.cpu().tolist()
    torch.cuda.synchronize(0)
    wall_ms = (perf_counter_ns() - start) / 1e6
    boxes = [
        {
            "box": [round(x), round(y) + 64, round(r), round(b) + 64],
            "conf": score,
            "cls": int(cls),
        }
        for x, y, r, b, score, cls in data
    ]
    return {"detections": boxes, "speed": dict(result.speed, wall_ms=wall_ms)}


def benchmark(tag, repeats):
    if repeats < 1 or not tag.replace("_", "").isalnum():
        raise ValueError("Use a positive repeat count and a simple output tag")
    dest = OUT / "bench" / tag
    dest.mkdir(parents=True, exist_ok=False)
    images = list(frames())
    yolo, torch = setup()
    models = {
        name: yolo(str(OUT / "models" / f"pilot_{name}/weights/best.pt"))
        for name in ("yolo11s", "yolo26s")
    }
    for model in models.values():
        for image in images[:20]:
            predict(model, image, torch)
        if model.predictor.model.fp16:
            raise RuntimeError("Expected FP32")
    summary = []
    for run in range(1, repeats + 1):
        for name in (models if run % 2 else reversed(models)):
            rows = [
                dict(id=i, **predict(models[name], image, torch))
                for i, image in enumerate(images)
            ]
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
    args = parser.parse_args()
    benchmark(args.tag, args.repeats)
