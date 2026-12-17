"""Explicitly targeted Android observations. Never auto-select another device."""
import re
import subprocess
import time
from contextlib import closing
from dataclasses import dataclass

import cv2
import numpy as np
from clashroyalebuildabot.constants.paths import ADB_PATH
from clashroyalebuildabot.constants.screenshot import SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH
from clashroyalebuildabot.jpeg_screen import DISPLAY_OFF, JpegScreen

from .scrcpy import ScrcpyScreen, downscale_rgb


@dataclass(frozen=True)
class Display:
    sdk: int
    size: str
    density: int
    package: str | None


def focused_package(output: str) -> str:
    for line in output.splitlines():
        if "mCurrentFocus=" in line:
            match = re.search(r"\s([\w.]+)/[\w.$]+", line)
            if match:
                return match[1]
    raise RuntimeError("Cannot confirm the foreground package")


def shell(serial: str, *args: str) -> str:
    return subprocess.check_output(
        [ADB_PATH, "-s", serial, "shell", *args],
        timeout=10, encoding="utf-8", errors="replace",
    ).strip()


def foreground(serial):
    # Android 12L reports mCurrentFocus in "displays". A foreground system
    # overlay must not silently fall back to the app underneath it.
    output = shell(serial, "dumpsys", "window", "displays")
    if "mCurrentFocus=" not in output:
        output = shell(serial, "dumpsys", "window")
    try:
        return focused_package(output)
    except RuntimeError:
        return None


def probe(serial):
    return Display(
        int(shell(serial, "getprop", "ro.build.version.sdk")),
        shell(serial, "wm", "size").split()[-1],
        int(shell(serial, "wm", "density").split()[-1]),
        foreground(serial),
    )


def package_version(serial, package):
    if not re.fullmatch(r"[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)+", package):
        raise ValueError("Invalid package name")
    details = shell(serial, "dumpsys", "package", package)
    match = re.search(r"\bversionName=(\S+)", details)
    return match[1] if match else None


def validate(display: Display, profile: str, expected: str, official: str, backend="jpeg"):
    if backend not in {"jpeg", "png", "scrcpy"}:
        raise ValueError(f"Unsupported backend: {backend}")
    if backend == "jpeg" and (display.sdk < 34 or display.size != "720x1280"):
        raise ValueError(f"Require API 34+ and portrait 720x1280, got {display}")
    if backend == "png" and display.size not in {"720x1280", "1440x2560"}:
        raise ValueError("PNG sampling expects 720x1280 or 1440x2560 portrait")
    if backend == "scrcpy" and display.size != "720x1280":
        raise ValueError(f"scrcpy sampling expects portrait 720x1280, got {display}")
    if not expected or expected != display.package:
        raise ValueError("Check the foreground app with probe, then supply its --package")
    if (profile == "official") != (expected == official):
        raise ValueError("Client profile conflicts with the configured official package")


def screencap(serial):
    data = subprocess.check_output(
        [ADB_PATH, "-s", serial, "exec-out", "screencap", "-p"], timeout=12
    )
    received = time.monotonic_ns()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("ADB did not return a PNG")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR_RGB)
    if image is None or image.shape[1::-1] not in {(720, 1280), (1440, 2560)}:
        raise RuntimeError("Invalid capture or orientation changed")
    return image, received, data


def png_stream(serial, package, seconds, fps, *, expected_size=None, keep_native=False):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        start = time.monotonic()
        if foreground(serial) != package:
            raise RuntimeError("Foreground changed. Capture stopped.")
        image, received, data = screencap(serial)
        if foreground(serial) != package:
            raise RuntimeError("Foreground changed. Discarded frame.")
        if expected_size and image.shape[1::-1] != expected_size:
            raise RuntimeError("Display size changed. Start a new session.")
        rgb = cv2.resize(image, (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT),
                         interpolation=cv2.INTER_AREA)
        yield rgb, received, None, None, data if keep_native else None
        time.sleep(max(0, 1 / fps - (time.monotonic() - start)))


def stream(serial, package, seconds, fps):
    # Use the upstream frame-only transport. Emulator() can change wm size,
    # reconnect another device or open an input shell, none needed for Day 1.
    with closing(JpegScreen(serial)) as screen:
        if screen.client.display_size != (720, 1280):
            raise RuntimeError("Unexpected orientation or display size")
        end = time.monotonic() + seconds
        check_at = last = 0
        while time.monotonic() < end:
            now = time.monotonic()
            if now >= check_at:
                if foreground(serial) != package:
                    raise RuntimeError("Foreground changed. Capture stopped.")
                check_at = now + 1
            frame = screen.frame()
            received = time.monotonic_ns()
            if frame.status == DISPLAY_OFF:
                raise RuntimeError("Display switched off")
            if frame.image is not None and frame.captured > last:
                last = frame.captured
                yield frame.image, received, frame.captured, None, None
            time.sleep(max(0, 1 / fps - (time.monotonic() - now)))


def _encode_png(rgb: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError("Failed to encode native PNG frame")
    return data.tobytes()


def scrcpy_stream(
    serial,
    package,
    seconds,
    fps,
    *,
    bitrate=4_000_000,
    focus_interval_s=2.0,
    keep_native=False,
):
    if foreground(serial) != package:
        raise RuntimeError("Foreground changed. Capture stopped.")
    with closing(
        ScrcpyScreen(
            serial,
            max_fps=fps,
            bitrate=bitrate,
            expected_size=(720, 1280),
        )
    ) as screen:
        end = time.monotonic() + seconds
        check_at = time.monotonic() + focus_interval_s
        last_seq = 0
        period = 1.0 / fps
        while True:
            now = time.monotonic()
            remaining = end - now
            if remaining <= 0:
                break
            if now >= check_at:
                if foreground(serial) != package:
                    raise RuntimeError("Foreground changed. Capture stopped.")
                check_at = now + focus_interval_s
            frame = screen.latest(after_seq=last_seq, timeout=min(1.0, remaining))
            if frame is None:
                continue
            last_seq = frame.seq
            rgb = downscale_rgb(frame.rgb_native)
            native = _encode_png(frame.rgb_native) if keep_native else None
            yield rgb, frame.received_ns, frame.pts_us / 1e6, None, native
            elapsed = time.monotonic() - now
            if elapsed < period:
                time.sleep(min(period - elapsed, max(0.0, end - time.monotonic())))
