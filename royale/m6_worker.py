"""One shared RGB slot. Only the strict vision worker imports CUDA and YOLO."""

from contextlib import redirect_stdout
import json
from multiprocessing.shared_memory import SharedMemory
import sys

import cv2
import numpy as np

from .m6_detector import Detector
from .m6_train import setup
from .m6_trt import digest
from .m6_sample import OUT

MODEL = "yolo26s"
ENGINES = OUT / "engines/fp16_1218"
ENGINE_SHA = "222246489ac1e8787c73175456d5cc1138f504a7c0a05a00890d5733721a98c0"
SHAPE = (1280, 720, 3)


def run(shared):
    cv2.setNumThreads(1)
    rgb = np.ndarray(SHAPE, dtype=np.uint8, buffer=shared.buf)
    with redirect_stdout(sys.stderr):
        yolo, torch = setup()
        if digest(ENGINES / f"{MODEL}.engine") != ENGINE_SHA:
            raise ValueError("Frozen engine changed")
        detector = Detector(MODEL, yolo, torch, ENGINES, strict=True)
        for _ in range(20):
            detector(cv2.cvtColor(rgb[64:1024], cv2.COLOR_RGB2BGR))
    print(json.dumps(dict(v=1, id=0, engine=ENGINE_SHA)), flush=True)
    for line in sys.stdin:
        msg = json.loads(line)
        with redirect_stdout(sys.stderr):
            result = detector(cv2.cvtColor(rgb[64:1024], cv2.COLOR_RGB2BGR))
        print(json.dumps(dict(v=1, id=msg["id"], **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    memory = SharedMemory(name=sys.argv[1])
    try:
        run(memory)
    finally:
        memory.close()
