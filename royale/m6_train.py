"""Isolated CUDA pilot. Run only from the vision venv."""

import argparse
import os
import sys
from pathlib import Path

from .m6_sample import OUT, RUNS, read, write
from .m6_weights import WEIGHTS, weight


def setup():
    cfg = OUT / "cfg"
    cfg.mkdir(exist_ok=True, parents=True)
    os.environ.update(
        YOLO_CONFIG_DIR=str(cfg),
        YOLO_OFFLINE="true",
        YOLO_VERBOSE="false",
        WANDB_MODE="disabled",
        COMET_MODE="DISABLED",
        PIP_DISABLE_PIP_VERSION_CHECK="1",
    )
    # Some local Torch wheels have a missing bundled packaging module.
    import importlib.util

    if not (
        Path(importlib.util.find_spec("torch").origin).parent
        / "_vendor/packaging/version.py"
    ).exists():
        import packaging.version

        sys.modules.setdefault("torch._vendor.packaging.version", packaging.version)
    import torch

    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this pilot")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    return YOLO, torch


def train(name, smoke, epochs, batch):
    yolo, torch = setup()
    weights = weight(name + ".pt")
    weight("yolo26n.pt")
    os.chdir(WEIGHTS.parent)
    model = yolo(str(weights))
    dataset = "smoke" if smoke else "pilot"
    dest = OUT / "models" / (dataset + "_" + name)
    if (dest / "weights/best.pt").exists():
        raise FileExistsError(dest)

    def epoch(trainer):
        if trainer.epoch >= trainer.epochs:
            return
        print(
            name,
            trainer.epoch + 1,
            "of",
            trainer.epochs,
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "GiB",
            flush=True,
        )

    model.add_callback("on_fit_epoch_end", epoch)
    model.train(
        data=str(OUT / "pilot" / (dataset + ".yaml")),
        project=str(dest.parent),
        name=dest.name,
        imgsz=960,
        batch=batch,
        epochs=1 if smoke else epochs,
        device=0,
        amp=True,
        workers=0,
        cache=False if smoke else "ram",
        seed=42,
        deterministic=True,
        mosaic=0.0,
        mixup=0.0,
        close_mosaic=0,
        fliplr=0.0,
        flipud=0.0,
        scale=0.12,
        hsv_h=0.0,
        hsv_s=0.08,
        hsv_v=0.08,
        translate=0.04,
        optimizer="AdamW",
        lr0=0.001,
        nbs=16,
        plots=False,
        verbose=False,
        save=True,
        exist_ok=True,
    )
    print("Saved", dest, flush=True)


def predict(name):
    import cv2

    yolo, _ = setup()
    model = yolo(str(OUT / "models" / ("pilot_" + name) / "weights/best.pt"))
    rows = []
    for s in read(OUT / "sample.jsonl"):
        im = cv2.imread(str(RUNS / s["game"] / f"native/{s['frame_id']:06d}.png"))
        result = model.predict(
            im[64:1024], device=0, imgsz=960, rect=False, conf=0.1, verbose=False
        )[0]
        boxes = []
        for x, y, r, b, score, cls in result.boxes.data.cpu().tolist():
            boxes.append(
                {
                    "box": [round(x), round(y) + 64, round(r), round(b) + 64],
                    "conf": score,
                    "cls": int(cls),
                }
            )
        rows.append({"id": s["id"], "detections": boxes, "speed": result.speed})
    write(OUT / (name + ".jsonl"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "pilot", "predict"])
    parser.add_argument("model", choices=["yolo11s", "yolo26s"])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "predict":
        predict(args.model)
    else:
        train(args.model, args.mode == "smoke", args.epochs, args.batch)
