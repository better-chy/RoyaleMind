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
        output_names=["output0"],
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
    monkeypatch.setattr(m6_detector, "engine_path", lambda *_: ("local.engine", "sha"))
    monkeypatch.setattr(m6_detector, "predictor_for", Mock())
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


def test_double_failure_quarantines_rejected_engine(monkeypatch):
    monkeypatch.setattr(m6_detector, "engine_path", lambda *_: ("local.engine", "sha"))
    monkeypatch.setattr(m6_detector, "predictor_for", Mock())
    predict = Mock(return_value="untrusted")
    monkeypatch.setattr(m6_detector, "predict", predict)
    monkeypatch.setattr(m6_detector, "check_backend", Mock(side_effect=ValueError("bad head")))
    detector = m6_detector.Detector("yolo11s", Mock(side_effect=[Mock(), OSError()]), None, "dir")
    with pytest.warns(RuntimeWarning, match="bad head"), pytest.raises(OSError):
        detector(1)
    for i in (2, 3):
        with pytest.raises(RuntimeError, match="unusable"):
            detector(i)
    assert detector.model is None and predict.call_count == 1


@pytest.mark.parametrize("strict", [True, False])
def test_swap_before_first_load(monkeypatch, tmp_path, strict):
    import sys

    monkeypatch.setattr(m6_trt, "OUT", tmp_path)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10"))
    monkeypatch.chdir(tmp_path)
    pt = m6_trt.weights("yolo11s")
    pt.parent.mkdir(parents=True)
    pt.write_bytes(b"checkpoint")
    path = tmp_path / "yolo11s.engine"
    path.write_bytes(b"engine11")
    info = dict(weights=m6_trt.digest(pt), engine=m6_trt.digest(path), tensorrt="10")
    path.with_suffix(".json").write_text(json.dumps(info))
    monkeypatch.setattr(m6_detector, "predictor_for", lambda *args: args)

    def lazy(model, image, torch, predictor=None):
        if model == "trt":
            assert predictor[0] == path
            return m6_trt.engine_bytes(*predictor)
        return "original"

    monkeypatch.setattr(m6_detector, "predict", lazy)
    det = m6_detector.Detector("yolo11s", Mock(side_effect=["trt", "pt"]), None, ".", strict=strict)
    path.write_bytes(b"engine26")
    if strict:
        with pytest.raises(ValueError, match="before load"):
            det(1)
    else:
        with pytest.warns(RuntimeWarning, match="before load"):
            assert det(1) == "original"
        assert not det.trt and det(2) == "original"


def test_frozen_engine_rejects_replaced_manifest_and_plan(monkeypatch, tmp_path):
    import sys

    monkeypatch.setattr(m6_trt, "OUT", tmp_path)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10"))
    pt = m6_trt.weights("yolo26s")
    pt.parent.mkdir(parents=True)
    pt.write_bytes(b"checkpoint")
    path = tmp_path / "yolo26s.engine"

    def replace(header):
        path.write_bytes(len(header).to_bytes(4, "little") + header + b"plan")
        info = dict(weights=m6_trt.digest(pt), engine=m6_trt.digest(path), tensorrt="10")
        path.with_suffix(".json").write_text(json.dumps(info))
        return info["engine"]

    pin = replace(b"{}")
    assert m6_trt.engine_bytes(path, pin) == ({}, b"plan", pin)
    monkeypatch.setattr(m6_detector, "predictor_for", lambda *args: args)
    yolo = Mock()
    det = m6_detector.Detector("yolo26s", yolo, None, tmp_path, strict=True, expected_engine_sha=pin)
    assert replace(b"{} ") != pin
    with pytest.raises(ValueError, match="before load"):
        m6_trt.engine_bytes(*det.predictor)
    with pytest.raises(ValueError, match="Frozen engine changed"):
        m6_detector.Detector("yolo26s", yolo, None, tmp_path, strict=True, expected_engine_sha=pin)
    assert yolo.call_count == 1


def test_shadow_worker_requires_loaded_digest_after_warmup(monkeypatch, capsys):
    from royale import m6_worker as worker

    detector = Mock(engine_sha="different")
    factory = Mock(return_value=detector)
    monkeypatch.setattr(worker, "Detector", factory)
    monkeypatch.setattr(worker, "setup", lambda: ("yolo", "torch"))
    shared = SimpleNamespace(buf=bytearray(int(np.prod(worker.SHAPE))))
    with pytest.raises(ValueError, match="loaded engine"):
        worker.run(shared)
    factory.assert_called_once_with(worker.MODEL, "yolo", "torch", worker.ENGINES,
                                    strict=True, expected_engine_sha=worker.ENGINE_SHA)
    assert detector.call_count == 20
    assert not capsys.readouterr().out


def test_dev_manifest_rejects_duplicate_and_diagnostic_drift(monkeypatch, tmp_path):
    from royale import m6_sample as sample

    monkeypatch.setattr(sample, "OUT", tmp_path)
    for kind in ("sample", "diag"):
        (tmp_path / f"{kind}.jsonl").write_bytes(b"{}")
        with pytest.raises(ValueError, match="Changed"):
            sample.frozen(kind)
    frames = [dict(id=i, game="a", frame_id=i) for i in range(200)]
    rows = [dict(s) for s in frames]
    monkeypatch.setattr(sample, "frozen", {"sample": frames, "diag": rows}.__getitem__)
    assert sample.development() == rows
    rows[0]["frame_id"] = 201
    with pytest.raises(ValueError, match="Stale"):
        sample.development()
    frames[0]["frame_id"] = 1
    with pytest.raises(ValueError, match="duplicate"):
        sample.development()
