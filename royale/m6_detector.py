"""Single-stream M6 detector for offline prediction and shadow runs."""

import warnings
from time import perf_counter_ns

from .m6_trt import check_backend, engine_path, predictor_for, weights


def predict(model, image, torch, *, predictor=None):
    torch.cuda.synchronize(0)
    start = perf_counter_ns()
    result = model.predict(
        image, device=0, imgsz=960, rect=False, conf=0.1, verbose=False, half=False,
        predictor=predictor,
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

    def __init__(self, name, yolo, torch, engines=None, *, strict=False, expected_engine_sha=None):
        self.pt = weights(name)
        self.yolo = yolo
        self.torch = torch
        self.strict = strict
        self.trt = engines is not None
        self.engine_sha = None
        if expected_engine_sha is not None and not (self.trt and strict):
            raise ValueError("Frozen inference requires a strict engine")
        self.checked = False
        if self.trt:
            try:
                path, digest = engine_path(name, engines)
                if expected_engine_sha is not None and digest != expected_engine_sha:
                    raise ValueError("Frozen engine changed")
                self.predictor = predictor_for(path, expected_engine_sha or digest)
                self.model = yolo(str(path), task="detect")
            except Exception as error:
                if strict:
                    raise
                self._fallback(error)
        else:
            self.model = yolo(str(self.pt))

    def _fallback(self, error):
        # Quarantine first. A failed .pt load must never expose the old engine.
        self.model = None
        self.engine_sha = None
        self.checked = False
        warnings.warn(f"TensorRT disabled, using {self.pt}: {error}", RuntimeWarning)
        self.model = self.yolo(str(self.pt))
        self.trt = False

    def __call__(self, image):
        if self.model is None:
            raise RuntimeError("Detector unusable after backend failure")
        if not self.trt:
            return predict(self.model, image, self.torch)
        try:
            row = predict(self.model, image, self.torch, predictor=self.predictor)
            # The engine and its execution context are lazy-loaded on first use.
            if not self.checked:
                backend = self.model.predictor.model.backend
                check_backend(backend)
                self.engine_sha = backend.engine_sha
                self.checked = True
            return row
        except Exception as error:
            if self.strict:
                self.model = None
                raise
            self._fallback(error)
        return predict(self.model, image, self.torch)
