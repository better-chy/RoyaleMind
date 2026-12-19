"""Single-stream M6 detector for offline prediction and shadow runs."""

import warnings
from time import perf_counter_ns

from .m6_trt import check_backend, engine_path, weights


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


class Detector:
    """Reuse one Ultralytics predictor. An engine failure disables it for this run."""

    def __init__(self, name, yolo, torch, engines=None, *, strict=False):
        self.pt = weights(name)
        self.yolo = yolo
        self.torch = torch
        self.strict = strict
        self.trt = engines is not None
        self.checked = False
        if self.trt:
            try:
                self.model = yolo(str(engine_path(name, engines)), task="detect")
            except Exception as error:
                if strict:
                    raise
                self._fallback(error)
        else:
            self.model = yolo(str(self.pt))

    def _fallback(self, error):
        warnings.warn(f"TensorRT disabled, using {self.pt}: {error}", RuntimeWarning)
        self.trt = False
        self.model = self.yolo(str(self.pt))

    def __call__(self, image):
        if not self.trt:
            return predict(self.model, image, self.torch)
        try:
            row = predict(self.model, image, self.torch)
            # The engine and its execution context are lazy-loaded on first use.
            if not self.checked:
                check_backend(self.model.predictor.model.backend)
                self.checked = True
            return row
        except Exception as error:
            if self.strict:
                raise
            self._fallback(error)
        return predict(self.model, image, self.torch)
