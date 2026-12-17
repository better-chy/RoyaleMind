import struct
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from royale import device, scrcpy


def test_parse_scrcpy_v5_headers():
    session_hdr = struct.pack(">QI", scrcpy.PACKET_FLAG_SESSION | 720, 1280)
    parsed = scrcpy.parse_packet_header(session_hdr)
    assert parsed == scrcpy.PacketHeader(kind="session", size=0, width=720, height=1280)

    cfg_hdr = struct.pack(">QI", scrcpy.PACKET_FLAG_CONFIG, 32)
    assert scrcpy.parse_packet_header(cfg_hdr) == scrcpy.PacketHeader(kind="config", size=32)

    kf_hdr = struct.pack(">QI", scrcpy.PACKET_FLAG_KEY_FRAME | 2312340098, 124036)
    assert scrcpy.parse_packet_header(kf_hdr) == scrcpy.PacketHeader(
        kind="frame", size=124036, pts_us=2312340098, keyframe=True
    )

    normal_hdr = struct.pack(">QI", 2312368900, 1394)
    assert scrcpy.parse_packet_header(normal_hdr) == scrcpy.PacketHeader(
        kind="frame", size=1394, pts_us=2312368900, keyframe=False
    )

    with pytest.raises(ValueError, match="12-byte"):
        scrcpy.parse_packet_header(b"\x00" * 8)


def test_validate_scrcpy_allows_sdk32_portrait():
    ok_display = device.Display(32, "720x1280", 320, "nullsroyale.rel.free")
    device.validate(ok_display, "nulls", "nullsroyale.rel.free", "com.supercell.clashroyale", "scrcpy")

    for bad_size in ("1280x720", "1440x2560"):
        bad_display = device.Display(32, bad_size, 320, "nullsroyale.rel.free")
        with pytest.raises(ValueError, match="720x1280"):
            device.validate(
                bad_display, "nulls", "nullsroyale.rel.free", "com.supercell.clashroyale", "scrcpy"
            )

    with pytest.raises(ValueError, match="Unsupported backend"):
        device.validate(ok_display, "nulls", "nullsroyale.rel.free", "com.supercell.clashroyale", "other")


def test_verify_server_binary_guards(tmp_path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        scrcpy.verify_server_binary(missing)

    corrupt = tmp_path / "scrcpy-server-v5.1"
    corrupt.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        scrcpy.verify_server_binary(corrupt)


def test_scrcpy_stream_focus_and_downscale(monkeypatch):
    closed = []
    native = np.full((1280, 720, 3), (40, 100, 210), dtype=np.uint8)
    fake_frame = scrcpy.ScrcpyFrame(
        rgb_native=native,
        received_ns=123456789,
        pts_us=2_500_000,
        seq=1,
        width=720,
        height=1280,
    )

    class FakeScreen:
        def __init__(self, *args, **kwargs):
            self.calls = 0

        def latest(self, *, after_seq=0, timeout=5.0):
            self.calls += 1
            return fake_frame if after_seq < fake_frame.seq else None

        def close(self):
            closed.append(True)

    monkeypatch.setattr(device, "ScrcpyScreen", FakeScreen)
    monkeypatch.setattr(device, "foreground", lambda s: "other.app")
    with pytest.raises(RuntimeError, match="Foreground changed"):
        next(device.scrcpy_stream("serial", "nullsroyale.rel.free", 1, 10))
    assert closed == []

    monkeypatch.setattr(device, "foreground", lambda s: "nullsroyale.rel.free")
    gen = device.scrcpy_stream("serial", "nullsroyale.rel.free", 1, 10, keep_native=True)
    rgb, received_ns, captured_s, origin, native_png = next(gen)
    gen.close()
    assert closed == [True]
    assert rgb.shape == (652, 368, 3)
    assert tuple(rgb[0, 0]) == (40, 100, 210)
    assert received_ns == 123456789
    assert captured_s == pytest.approx(2.5)
    assert origin is None
    assert native_png is not None and native_png.startswith(b"\x89PNG\r\n\x1a\n")
    decoded = cv2.imdecode(np.frombuffer(native_png, np.uint8), cv2.IMREAD_COLOR_RGB)
    assert decoded.shape == (1280, 720, 3)
    assert tuple(decoded[0, 0]) == (40, 100, 210)


def test_scrcpy_device_readonly_guard(monkeypatch):
    import time

    native = np.full((1280, 720, 3), (12, 34, 56), dtype=np.uint8)
    now_ns = time.monotonic_ns()
    fresh_frame = scrcpy.ScrcpyFrame(
        rgb_native=native,
        received_ns=now_ns,
        pts_us=1_000_000,
        seq=1,
        width=720,
        height=1280,
    )
    stale_frame = scrcpy.ScrcpyFrame(
        rgb_native=native,
        received_ns=now_ns - 5_000_000_000,
        pts_us=2_000_000,
        seq=2,
        width=720,
        height=1280,
    )
    calls = []
    closed = []

    def fake_latest(*, after_seq=0, timeout=5.0):
        calls.append(after_seq)
        if after_seq == 0:
            return fresh_frame
        if after_seq == 1:
            return stale_frame
        return None

    monkeypatch.setattr(
        scrcpy,
        "ScrcpyScreen",
        lambda *a, **k: SimpleNamespace(
            latest=fake_latest,
            close=lambda: closed.append(True),
        ),
    )

    dev = scrcpy.ScrcpyDevice("serial", read_only=True, max_frame_age_s=1.0)
    shot = dev.take_screenshot()
    assert shot is not None and shot.shape == (652, 368, 3)
    assert dev.last_native_frame is fresh_frame
    # Second call passes after_seq=1 and rejects stale frame (>1.0s old).
    assert dev.take_screenshot() is None
    assert calls == [0, 1]

    with pytest.raises(PermissionError, match="read-only"):
        dev.click(100, 200)
    with pytest.raises(PermissionError, match="read-only"):
        dev.tap_sequence([(100, 200)])
    with pytest.raises(PermissionError, match="read-only"):
        dev.swipe(10, 20, 30, 40)
    with pytest.raises(NotImplementedError):
        dev.load_deck([])

    dev.close()
    assert closed == [True]


def test_recvall_preserves_bytes_across_socket_timeout():
    import socket
    import threading

    chunks = iter([b"abcd", socket.timeout(), b"efghijkl"])

    class PartialSock:
        def recv(self, n):
            item = next(chunks)
            if isinstance(item, BaseException):
                raise item
            return item[:n]

    assert scrcpy._recvall(PartialSock(), 12, threading.Event()) == b"abcdefghijkl"
