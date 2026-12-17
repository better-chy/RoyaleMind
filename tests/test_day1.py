import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from clashroyalebuildabot.constants.screenshot import TIMER_BOX
from clashroyalebuildabot.game import ScreenName

from royale import device
from royale.__main__ import load_deck, main, replay, shadow
from royale.recorder import png


def test_probe_parsing():
    assert device.focused_package(
        "  mCurrentFocus=Window{dd4 u0 example.test/.GameActivity}"
    ) == "example.test"
    with pytest.raises(RuntimeError):
        device.focused_package("mCurrentFocus=null")


@pytest.mark.parametrize("sdk,size,pkg", [
    (31, "720x1280", "example.test"), (35, "1280x720", "example.test"),
    (35, "720x1280", "official.app"), (35, "720x1280", ""),
])
def test_guard(sdk, size, pkg):
    with pytest.raises(ValueError):
        device.validate(device.Display(sdk, size, 320, pkg), "nulls", pkg, "official.app")


def test_live_stops_on_switch(monkeypatch):
    closed = []
    screen = SimpleNamespace(client=SimpleNamespace(display_size=(720, 1280)),
                             close=lambda: closed.append(True))
    monkeypatch.setattr(device, "JpegScreen", lambda serial: screen)
    monkeypatch.setattr(device, "foreground", lambda serial: "other.app")
    with pytest.raises(RuntimeError, match="Foreground changed"):
        next(device.stream("example", "example.test", 1, 5))
    assert closed == [True]


def test_valid_device_and_deck_guard():
    device.validate(device.Display(35, "720x1280", 320, "example.test"),
                    "nulls", "example.test", "official.app")
    with pytest.raises(ValueError):
        load_deck({"deck": ["cannon"] * 8})


def test_no_policy_outside_battle():
    for screen in ScreenName:
        if screen != ScreenName.IN_GAME:
            assert shadow(None, SimpleNamespace(screen=screen)) is None


def test_sdk32_allows_png_only():
    display = device.Display(32, "1440x2560", 640, "example.test")
    with pytest.raises(ValueError):
        device.validate(display, "nulls", "example.test", "official.app")
    device.validate(display, "nulls", "example.test", "official.app", "png")


def test_system_overlay_blocks_capture(monkeypatch):
    monkeypatch.setattr(device, "shell", lambda *args: (
        "mCurrentFocus=Window{123 u0 NotificationShade}\n"
        "mFocusedApp=ActivityRecord{01 u0 example.test/.GameActivity}"
    ))
    assert device.foreground("example") is None


def test_png_rechecks_focus(monkeypatch):
    packages = iter(["example.test", "other.app"])
    monkeypatch.setattr(device, "foreground", lambda s: next(packages))
    monkeypatch.setattr(device, "screencap", lambda s: (np.zeros((1280, 720, 3)), 42, b""))
    with pytest.raises(RuntimeError, match="Discarded"):
        next(device.png_stream("example", "example.test", 1, 5))


def test_png_without_adb(monkeypatch):
    ok, raw = cv2.imencode(".png", np.full((2560, 1440, 3), (2, 10, 120), np.uint8))
    assert ok
    monkeypatch.setattr(device.subprocess, "check_output", lambda *a, **k: raw.tobytes())
    monkeypatch.setattr(device, "foreground", lambda s: "example.test")
    rgb, _, captured, _, native = next(device.png_stream("example", "example.test", 1, 5))
    assert native is None
    assert captured is None and rgb.shape == (652, 368, 3)
    assert tuple(rgb[0, 0]) == (120, 10, 2)
    with pytest.raises(RuntimeError, match="Display size changed"):
        next(device.png_stream("example", "example.test", 1, 5, expected_size=(720, 1280)))


def test_native_png_preserved(tmp_path, monkeypatch):
    from contextlib import closing
    import hashlib
    from royale.recorder import Recorder

    source = np.zeros((1280, 720, 3), np.uint8)
    source[2, 3] = (255, 255, 255)
    raw = cv2.imencode(".png", source)[1].tobytes()
    monkeypatch.setattr(device, "foreground", lambda s: "example.test")
    monkeypatch.setattr(device.subprocess, "check_output", lambda *a, **k: raw)
    rgb, *_, native = next(device.png_stream("example", "example.test", 1, 5, keep_native=True))
    with closing(Recorder(tmp_path, {"native_frames": True})) as rec:
        rec.record(rgb, None, native_png=native)
        with pytest.raises(ValueError):
            rec.record(rgb, None)
    row = json.loads((rec.path / "events.jsonl").read_text())
    assert (rec.path / row["native_image"]).read_bytes() == raw
    assert row["native_sha256"] == hashlib.sha256(raw).hexdigest()
    assert np.array_equal(next(replay(rec.path / "native"))[0], rgb)


def test_replay_size_and_rgb(tmp_path):
    image = tmp_path / "test.png"
    png(image, np.full((1280, 720, 3), (30, 80, 200), np.uint8))
    rgb, *_ = next(replay(image))
    assert rgb.shape == (652, 368, 3)
    assert tuple(rgb[0, 0]) == (30, 80, 200)
    png(image, np.zeros((720, 1280, 3), np.uint8))
    with pytest.raises(ValueError):
        next(replay(image))


def test_cli_readonly_replay(tmp_path, monkeypatch):
    # Use the pinned project's small test crops. These are not private-server frames.
    samples = Path(__file__).resolve().parents[1] / "vendor/crbab/tests/data"
    frames = tmp_path / "samples"
    frames.mkdir()
    def make(name, *parts):
        rgb = np.full((652, 368, 3), 30, np.uint8)
        for filename, (x, y, right, bottom) in parts:
            crop = cv2.imread(str(samples / filename), cv2.IMREAD_COLOR_RGB)
            rgb[y:bottom, x:right] = crop
        png(frames / name, rgb)
    make("01.png", ("screens/battle_button.png", (124, 480, 248, 544)))
    make("02.png", ("numbers/timer_2_29.png", TIMER_BOX),
         ("elixir/elixir_7.png", (100, 618, 360, 646)))
    make("03.png", ("screens/play_again_button.png", (88, 578, 172, 615)),
         ("screens/ok_button.png", (196, 578, 280, 615)))
    make("04.png")
    output = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["royale", "replay", str(frames), "--out", str(output)])
    monkeypatch.setattr(device, "shell", lambda *args: pytest.fail("ADB invoked"))
    main()
    session, = output.iterdir()
    rows = [json.loads(line) for line in (session / "events.jsonl").read_text().splitlines()]
    assert [r["state"]["screen"] for r in rows] == ["lobby", "in_game", "end_of_game", "unknown"]
    assert rows[1]["state"]["elixir"] == 7
    assert rows[1]["state"]["time_left"] == 149
    assert rows[1]["state"]["towers"]["ally_king"]["hp"] is None
    assert rows[2]["proposal"] is None
    assert len(list((session / "overlay").glob("*.png"))) == 4
    assert all((session / row["image"]).is_file() for row in rows)
    meta = json.loads((session / "manifest.json").read_text())
    assert meta["input_enabled"] is False and meta["purpose"] == "diagnostic"
    assert meta["observed_language"] is None and meta["observed_deck"] is None
    assert meta["expected_language"] == "en" and len(meta["configured_deck"]) == 8
    assert json.loads((session / "summary.json").read_text())["screens"]["in_game"] == 1
