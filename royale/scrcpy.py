"""Android 12+ high-FPS H.264 capture via official scrcpy-server v5.1 and PyAV."""
from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import threading
import time

import av
import cv2
import numpy as np
from clashroyalebuildabot.constants.paths import ADB_PATH
from clashroyalebuildabot.constants.screenshot import SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH
from clashroyalebuildabot.game.cards import Card

ROOT = Path(__file__).resolve().parents[1]
SCRCPY_VERSION = "5.1"
SCRCPY_SERVER_NAME = f"scrcpy-server-v{SCRCPY_VERSION}"
SCRCPY_SERVER_URL = (
    f"https://github.com/Genymobile/scrcpy/releases/download/"
    f"v{SCRCPY_VERSION}/{SCRCPY_SERVER_NAME}"
)
SCRCPY_SERVER_SHA256 = "7adb82c9634e015df3b34d7eef44a2a0fde4cd2a5d302a886e438e47f15c1739"
DEFAULT_SERVER_PATH = ROOT / "vendor" / "scrcpy" / SCRCPY_SERVER_NAME
REMOTE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"

# scrcpy v4/v5 video packet header flags (12-byte header: >QI).
PACKET_FLAG_SESSION = 1 << 63
PACKET_FLAG_CONFIG = 1 << 62
PACKET_FLAG_KEY_FRAME = 1 << 61
PTS_MASK = (1 << 61) - 1


@dataclass(frozen=True)
class PacketHeader:
    kind: str  # "session" | "config" | "frame"
    size: int
    pts_us: int | None = None
    keyframe: bool = False
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class ScrcpyFrame:
    rgb_native: np.ndarray
    received_ns: int
    pts_us: int
    seq: int
    width: int
    height: int


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def verify_server_binary(path: Path = DEFAULT_SERVER_PATH) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run `python fetch_assets.py` to download {SCRCPY_SERVER_NAME}."
        )
    actual = sha256_file(path)
    if actual != SCRCPY_SERVER_SHA256:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: got {actual}, expected {SCRCPY_SERVER_SHA256}"
        )
    return path


def parse_packet_header(header: bytes) -> PacketHeader:
    if len(header) != 12:
        raise ValueError(f"Expected 12-byte scrcpy packet header, got {len(header)}")
    pts_flags, size_or_height = struct.unpack(">QI", header)
    if pts_flags & PACKET_FLAG_SESSION:
        width = pts_flags & 0xFFFFFFFF
        height = size_or_height
        return PacketHeader(kind="session", size=0, width=width, height=height)
    if pts_flags & PACKET_FLAG_CONFIG:
        return PacketHeader(kind="config", size=size_or_height)
    return PacketHeader(
        kind="frame",
        size=size_or_height,
        pts_us=pts_flags & PTS_MASK,
        keyframe=bool(pts_flags & PACKET_FLAG_KEY_FRAME),
    )


def downscale_rgb(rgb_native: np.ndarray) -> np.ndarray:
    if rgb_native.shape[1::-1] == (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT):
        return rgb_native
    return cv2.resize(
        rgb_native,
        (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )


def _recvall(sock: socket.socket, n: int, stop: threading.Event | None = None) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        if stop is not None and stop.is_set():
            return None
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            continue
        if not chunk:
            raise EOFError(f"scrcpy stream closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ScrcpyScreen:
    """Read-only H.264 stream reader backed by official scrcpy-server v5.1."""

    def __init__(
        self,
        serial: str,
        *,
        max_fps: int = 60,
        bitrate: int = 16_000_000,
        expected_size: tuple[int, int] | None = (720, 1280),
        server_path: Path = DEFAULT_SERVER_PATH,
        connect_timeout: float = 10.0,
    ) -> None:
        self.serial = serial
        self.max_fps = max_fps
        self.bitrate = bitrate
        self.expected_size = expected_size
        self.server_path = verify_server_binary(server_path)

        self.device_name = ""
        self.display_size: tuple[int, int] | None = None

        self._scid = f"{secrets.randbelow(0x7FFFFFFF):08x}"
        self._port: int | None = None
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._latest: ScrcpyFrame | None = None
        self._error: BaseException | None = None
        self._closed = False

        try:
            self._start(connect_timeout)
        except BaseException:
            self.close()
            raise

    def _start(self, connect_timeout: float) -> None:
        subprocess.run(
            [ADB_PATH, "-s", self.serial, "push", str(self.server_path), REMOTE_SERVER_PATH],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=15,
        )
        self._port = _free_local_port()
        subprocess.run(
            [
                ADB_PATH,
                "-s",
                self.serial,
                "forward",
                f"tcp:{self._port}",
                f"localabstract:scrcpy_{self._scid}",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        cmd = [
            ADB_PATH,
            "-s",
            self.serial,
            "shell",
            f"CLASSPATH={REMOTE_SERVER_PATH}",
            "app_process",
            "/",
            "com.genymobile.scrcpy.Server",
            SCRCPY_VERSION,
            f"scid={self._scid}",
            "tunnel_forward=true",
            "audio=false",
            "control=false",
            "cleanup=false",
            "video_codec=h264",
            f"max_fps={self.max_fps}",
            f"video_bit_rate={self.bitrate}",
            "send_dummy_byte=true",
            "send_device_meta=true",
            "send_codec_meta=true",
            "send_frame_meta=true",
            "log_level=warn",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )

        deadline = time.monotonic() + connect_timeout
        sock: socket.socket | None = None
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                msg = ""
                if self._proc.stdout is not None:
                    msg = self._proc.stdout.read().decode("utf-8", "replace").strip()
                raise RuntimeError(f"scrcpy-server exited prematurely: {msg}")
            try:
                cand = socket.create_connection(("127.0.0.1", self._port), timeout=1.0)
                cand.settimeout(2.0)
                dummy = cand.recv(1)
                if dummy == b"\x00":
                    sock = cand
                    break
                cand.close()
            except OSError:
                pass
            time.sleep(0.05)

        if sock is None:
            raise TimeoutError(f"Timed out connecting to scrcpy-server on {self.serial}")

        self._sock = sock
        self.device_name = (
            _recvall(sock, 64).split(b"\x00", 1)[0].decode("utf-8", "replace")
        )
        codec_id = _recvall(sock, 4)
        if codec_id != b"h264":
            raise RuntimeError(f"Expected h264 stream from scrcpy, got {codec_id!r}")

        # Consume initial session dimension header before spawning reader thread.
        first = parse_packet_header(_recvall(sock, 12))
        if first.kind != "session" or first.width is None or first.height is None:
            raise RuntimeError(f"Expected initial scrcpy v5 session header, got {first}")
        self._apply_size(first.width, first.height)

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"scrcpy-reader-{self._scid}",
            daemon=True,
        )
        self._thread.start()

    def _apply_size(self, width: int, height: int) -> None:
        size = (width, height)
        if self.expected_size is not None and size != self.expected_size:
            raise RuntimeError(
                f"Unexpected scrcpy display size {width}x{height}, expected "
                f"{self.expected_size[0]}x{self.expected_size[1]}"
            )
        self.display_size = size

    def _reader_loop(self) -> None:
        assert self._sock is not None
        codec = av.CodecContext.create("h264", "r")
        pending_config = b""
        seq = 0
        try:
            while not self._stop.is_set():
                raw_hdr = _recvall(self._sock, 12, self._stop)
                if raw_hdr is None:
                    break
                hdr = parse_packet_header(raw_hdr)
                if hdr.kind == "session":
                    assert hdr.width is not None and hdr.height is not None
                    self._apply_size(hdr.width, hdr.height)
                    continue
                payload = _recvall(self._sock, hdr.size, self._stop)
                if payload is None:
                    break
                if hdr.kind == "config":
                    pending_config += payload
                    continue
                data = pending_config + payload if pending_config else payload
                pending_config = b""
                assert hdr.pts_us is not None
                for frame in codec.decode(av.Packet(data)):
                    rgb = frame.to_ndarray(format="rgb24")
                    received_ns = time.monotonic_ns()
                    h, w = rgb.shape[:2]
                    if self.expected_size is not None and (w, h) != self.expected_size:
                        raise RuntimeError(
                            f"Decoded frame size {w}x{h} != expected "
                            f"{self.expected_size[0]}x{self.expected_size[1]}"
                        )
                    seq += 1
                    item = ScrcpyFrame(
                        rgb_native=rgb,
                        received_ns=received_ns,
                        pts_us=hdr.pts_us,
                        seq=seq,
                        width=w,
                        height=h,
                    )
                    with self._cond:
                        self._latest = item
                        self._cond.notify_all()
        except BaseException as exc:
            if not self._stop.is_set():
                with self._cond:
                    self._error = exc
                    self._cond.notify_all()

    def latest(self, *, after_seq: int = 0, timeout: float = 5.0) -> ScrcpyFrame | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if self._error is not None:
                    raise RuntimeError(f"scrcpy reader failed: {self._error}") from self._error
                if self._latest is not None and self._latest.seq > after_seq:
                    return self._latest
                if self._closed or self._stop.is_set():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            if self._proc.stdout is not None:
                try:
                    self._proc.stdout.close()
                except OSError:
                    pass
            self._proc = None
        if self._port is not None:
            subprocess.run(
                [ADB_PATH, "-s", self.serial, "forward", "--remove", f"tcp:{self._port}"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            self._port = None


class ScrcpyDevice:
    """CRBAB 2.0 Device protocol backed by ScrcpyScreen + persistent ADB shell."""

    def __init__(
        self,
        serial: str,
        *,
        max_fps: int = 60,
        bitrate: int = 16_000_000,
        read_only: bool = True,
        first_frame_timeout: float = 10.0,
        frame_timeout: float = 2.0,
        max_frame_age_s: float = 1.0,
    ) -> None:
        self.serial = serial
        self.read_only = read_only
        self.first_frame_timeout = first_frame_timeout
        self.frame_timeout = frame_timeout
        self.max_frame_age_s = max_frame_age_s
        self.screen = ScrcpyScreen(
            serial,
            max_fps=max_fps,
            bitrate=bitrate,
            expected_size=(720, 1280),
        )
        self.last_native_frame: ScrcpyFrame | None = None
        self._input_shell: subprocess.Popen | None = None
        self._input_lock = threading.Lock()
        self._closed = False

    def take_screenshot(self) -> np.ndarray | None:
        after_seq = 0 if self.last_native_frame is None else self.last_native_frame.seq
        timeout = (
            self.first_frame_timeout
            if self.last_native_frame is None
            else self.frame_timeout
        )
        frame = self.screen.latest(after_seq=after_seq, timeout=timeout)
        if frame is None:
            return None
        age_s = (time.monotonic_ns() - frame.received_ns) / 1e9
        if age_s > self.max_frame_age_s:
            return None
        self.last_native_frame = frame
        return downscale_rgb(frame.rgb_native)

    def _send_input(self, command: str) -> None:
        if self.read_only:
            raise PermissionError("ScrcpyDevice is in read-only mode; touch input is disabled")
        with self._input_lock:
            if self._closed:
                raise RuntimeError("ScrcpyDevice is closed")
            if self._input_shell is None or self._input_shell.poll() is not None:
                self._input_shell = subprocess.Popen(
                    [ADB_PATH, "-s", self.serial, "shell"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            assert self._input_shell.stdin is not None
            self._input_shell.stdin.write((command + "\n").encode("ascii"))
            self._input_shell.stdin.flush()

    def click(self, x: float, y: float) -> None:
        self._send_input(f"input tap {int(round(x))} {int(round(y))}")

    def tap_sequence(
        self, points: Sequence[tuple[float, float]], gap_s: float = 0.08
    ) -> None:
        for i, (x, y) in enumerate(points):
            if i > 0 and gap_s > 0:
                time.sleep(gap_s)
            self.click(x, y)

    def swipe(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: int = 300,
    ) -> None:
        self._send_input(
            f"input swipe {int(round(x1))} {int(round(y1))} "
            f"{int(round(x2))} {int(round(y2))} {int(duration_ms)}"
        )

    def load_deck(self, cards: Sequence[Card]) -> None:
        raise NotImplementedError("Manual deck setup is required for ScrcpyDevice")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._input_lock:
            if self._input_shell is not None:
                try:
                    if self._input_shell.stdin is not None:
                        self._input_shell.stdin.close()
                except OSError:
                    pass
                if self._input_shell.poll() is None:
                    self._input_shell.terminate()
                    try:
                        self._input_shell.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._input_shell.kill()
                self._input_shell = None
        self.screen.close()
