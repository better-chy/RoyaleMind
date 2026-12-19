import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from royale import m6_detector, m6_trt


def test_original_needs_no_engine(monkeypatch):
    monkeypatch.setattr(m6_detector, "engine_path", Mock(side_effect=AssertionError))
    yolo = Mock()
    detector = m6_detector.Detector("yolo11s", yolo, None)
    assert not detector.trt
    yolo.assert_called_once_with(str(m6_trt.weights("yolo11s")))


def test_corrupt_engine_falls_back_except_in_benchmark(tmp_path, monkeypatch):
    monkeypatch.setattr(m6_trt, "OUT", tmp_path)
    pt = m6_trt.weights("yolo26s")
    pt.parent.mkdir(parents=True)
    pt.write_bytes(b"original")
    engine = tmp_path / "yolo26s.engine"
    engine.write_bytes(b"broken")
    info = {"weights": m6_trt.digest(pt), "engine": "wrong"}
    engine.with_suffix(".json").write_text(json.dumps(info))
    yolo = Mock()
    with pytest.raises(ValueError, match="changed"):
        m6_detector.Detector("yolo26s", yolo, None, tmp_path, strict=True)
    yolo.assert_not_called()
    with pytest.warns(RuntimeWarning, match="changed"):
        detector = m6_detector.Detector("yolo26s", yolo, None, tmp_path)
    assert not detector.trt
    yolo.assert_called_once_with(str(m6_trt.weights("yolo26s")))


def test_raw_head_contract():
    backend = SimpleNamespace(
        metadata={"args": {"quantize": 16, "nms": None}},
        end2end=False,
        dynamic=False,
        fp16=False,
        names={0: "bar", 1: "badge"},
        bindings={
            "images": SimpleNamespace(shape=(1, 3, 960, 960), dtype=np.float32),
            "output0": SimpleNamespace(shape=(1, 6, 18900), dtype=np.float32),
        },
    )
    m6_trt.check_backend(backend)
    backend.bindings["output0"].shape = (1, 300, 6)
    with pytest.raises(ValueError):
        m6_trt.check_backend(backend)


@pytest.mark.parametrize("strict", [False, True])
def test_runtime_failure_retries_same_frame_only_in_auto(monkeypatch, strict):
    monkeypatch.setattr(m6_detector, "engine_path", lambda *_: "local.engine")
    predict = Mock(side_effect=[RuntimeError("enqueue failed"), "first", "second"])
    monkeypatch.setattr(m6_detector, "predict", predict)
    yolo = Mock(side_effect=["trt", "torch"])
    detector = m6_detector.Detector("yolo11s", yolo, None, "local", strict=strict)
    if strict:
        with pytest.raises(RuntimeError, match="enqueue failed"):
            detector(1)
        assert yolo.call_count == 1
        return
    with pytest.warns(RuntimeWarning, match="enqueue failed"):
        assert detector(1) == "first"
    assert detector(2) == "second"
    assert not detector.trt
    assert [call.args[:2] for call in predict.call_args_list] == [
        ("trt", 1),
        ("torch", 1),
        ("torch", 2),
    ]
