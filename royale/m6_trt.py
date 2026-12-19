"""Build local, fixed-shape M6 TensorRT engines in the isolated vision venv."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .m6_sample import OUT

MODELS = ("yolo11s", "yolo26s")


def weights(name):
    if name not in MODELS:
        raise ValueError(f"Unknown M6 model: {name}")
    return OUT / "models" / f"pilot_{name}/weights/best.pt"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def engine_path(name, directory):
    """Reject a stale engine before passing its bytes to TensorRT."""
    pt = weights(name)
    engine = (Path(directory) / f"{name}.engine").resolve()
    info = json.loads(engine.with_suffix(".json").read_text(encoding="utf8"))
    if info["weights"] != digest(pt) or info["engine"] != digest(engine):
        raise ValueError(f"Engine or weights changed for {name}")
    import tensorrt as trt

    if info["tensorrt"] != trt.__version__:
        raise ValueError("Rebuild the engine for the installed TensorRT version")
    return engine, info["engine"]


def engine_bytes(path, expected):
    # Ultralytics opens weights lazily. Verify the very buffer TRT will consume,
    # including its length-prefixed JSON header, against the original manifest.
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Engine changed before load: {path}")
    offset = 4 + int.from_bytes(data[:4], "little")
    return json.loads(data[4:offset]), data[offset:], actual


def predictor_for(path, expected):
    """Use the normal predictor and NMS, with a per-instance immutable TRT loader."""
    from types import SimpleNamespace

    import tensorrt as trt
    import torch
    from ultralytics.models.yolo.detect import DetectionPredictor
    from ultralytics.nn.autobackend import AutoBackend
    from ultralytics.nn.backends.tensorrt import TensorRTBackend

    class VerifiedEngine(TensorRTBackend):
        def load_model(self, weight):
            meta, plan, actual = engine_bytes(path, expected)
            self.apply_metadata(meta)
            self.names = {int(k): v for k, v in self.names.items()}
            self.logger = trt.Logger(trt.Logger.ERROR)
            self.runtime = trt.Runtime(self.logger)
            engine = self.model = self.runtime.deserialize_cuda_engine(plan)
            if engine is None:
                raise RuntimeError("TRT rejected engine")
            self.engine_sha = actual
            self.bindings = {}
            self.output_names = []
            for i in range(engine.num_io_tensors):
                key = engine.get_tensor_name(i)
                if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                    self.output_names.append(key)
                self.bindings[key] = SimpleNamespace(
                    dtype=trt.nptype(engine.get_tensor_dtype(key)),
                    shape=tuple(engine.get_tensor_shape(key)),
                )
            check_backend(self)
            self.context = engine.create_execution_context()
            for key, binding in self.bindings.items():
                binding.data = torch.zeros(binding.shape, device=self.device, dtype=torch.float32)
                if not self.context.set_tensor_address(key, binding.data.data_ptr()):
                    raise RuntimeError(f"TRT failed to bind {key}")
            stream = torch.cuda.Stream(self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                if not self.context.execute_async_v3(stream.cuda_stream):
                    raise RuntimeError("TRT warmup failed")
                stream.synchronize()
                with torch.cuda.graph(self.graph, stream=stream):
                    if not self.context.execute_async_v3(stream.cuda_stream):
                        raise RuntimeError("TRT capture failed")

    class Backend(AutoBackend):
        _BACKEND_MAP = {"engine": VerifiedEngine}

    class Predictor(DetectionPredictor):
        def setup_model(self, model, verbose=False):
            self.device = torch.device("cuda:0")
            with torch.cuda.device(self.device):
                self.model = Backend(model=str(path), device=self.device).eval()

    return Predictor


def check_backend(backend):
    # Ultralytics 8.4.160 uses FP32 I/O even with the TRT 10 FP16 builder flag.
    # Its fp16 property describes input conversion, not internal math.
    args = backend.metadata["args"]
    if (
        args["quantize"] != 16
        or args["nms"] is not None
        or backend.end2end
        or backend.dynamic
        or backend.fp16
        or backend.output_names != ["output0"]
        or any(v.dtype != np.float32 for v in backend.bindings.values())
        or backend.names != {0: "bar", 1: "badge"}
        or {k: tuple(v.shape) for k, v in backend.bindings.items()}
        != {"images": (1, 3, 960, 960), "output0": (1, 6, 18900)}
    ):
        raise ValueError("Expected fixed M6 FP16 engine with raw bar/badge predictions")


def build(directory):
    from .m6_train import setup

    yolo, torch = setup()
    import tensorrt as trt

    if not trt.__version__.startswith("10."):
        raise RuntimeError("This exporter requires TensorRT 10")
    directory.mkdir(parents=True, exist_ok=False)
    for name in MODELS:
        print(f"Building {name} (TensorRT {trt.__version__}, FP16)", flush=True)
        # The exporter writes next to the checkpoint. Keep original files untouched.
        with TemporaryDirectory(dir=directory) as tmp:
            pt = Path(tmp) / f"{name}.pt"
            shutil.copyfile(weights(name), pt)
            exported = yolo(str(pt)).export(
                format="engine",
                device=0,
                batch=1,
                imgsz=960,
                dynamic=False,
                quantize=16,
                nms=None,  # False selects the NMS-free head on supported models.
                simplify=False,
                opset=17,
                workspace=2,
            )
            engine = Path(exported).replace(directory / f"{name}.engine")
            info = {
                "weights": digest(pt),
                "engine": digest(engine),
                "tensorrt": trt.__version__,
                "gpu": torch.cuda.get_device_name(0),
            }
            engine.with_suffix(".json").write_text(
                json.dumps(info, indent=2), encoding="utf8"
            )
            print(engine, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for both engines")
    build(parser.parse_args().directory.resolve())
