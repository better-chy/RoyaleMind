"""Royale capture, replay, offline policy evaluation and match runner."""
import argparse
import json
import sys
import time
import tomllib
from contextlib import ExitStack, closing
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from clashroyalebuildabot import Cards, ScreenName, StateReader, install
from clashroyalebuildabot.constants.paths import JPEG_SERVER_PATH
from clashroyalebuildabot.constants.screenshot import SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT
from clashroyalebuildabot.detectors import openvino_model
from clashroyalebuildabot.detectors.button_detector import ButtonDetector

from . import device, layout, lobby, scrcpy
from .kata_adapter import FEATURE_VERSION
from .recorder import Recorder
from .runner import MatchRunner, RunnerConfig
from .policies import Decision, Observation, Session, make_policy, review
from .shadow import Shadow
from .state_adapter import CalibratedStateReader

ROOT = Path(__file__).resolve().parents[1]
INPUT = (SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT)


def load_deck(config):
    deck = config["deck"]
    if len(deck) != 8 or len(set(deck)) != 8:
        raise ValueError("Expected eight distinct cards")
    return [Cards.by_name(name) for name in deck]


def replay(source):
    paths = [source] if source.is_file() else sorted(
        p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if not paths:
        raise ValueError("No frames found")
    timestamps = {}
    log = paths[0].parent.parent / "events.jsonl"
    if paths[0].parent.name in {"frames", "native"} and log.is_file():
        field = "native_image" if paths[0].parent.name == "native" else "image"
        for line in log.read_text(encoding="utf8").splitlines():
            item = json.loads(line)
            if item.get(field):
                timestamps[Path(item[field]).name] = item.get("device_capture_s")
    for path in paths:
        rgb = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR_RGB)
        if rgb is None:
            raise ValueError(f"Invalid frame {path}")
        size = rgb.shape[1::-1]
        if size in {(720, 1280), (1440, 2560)}:
            rgb = cv2.resize(rgb, INPUT, interpolation=cv2.INTER_AREA)
        elif size != INPUT:
            raise ValueError(f"Unexpected input size {size}. Calibrate the crop before replay.")
        yield rgb, time.monotonic_ns(), timestamps.get(path.name), path.name, None


def shadow(policy, state):
    if state is None or state.screen != ScreenName.IN_GAME:
        return None
    return review(state, Decision(policy.choose(state)))


def verify_assets():
    if version("ClashRoyaleBuildABot") != "2.0.0":
        raise RuntimeError("Install the pinned CRBAB wheel")
    if not install.models_up_to_date():
        raise RuntimeError("Incomplete or mismatched weights. Check fetch_assets.py")
    if not install.adb_up_to_date() or not Path(JPEG_SERVER_PATH).is_file():
        raise RuntimeError("Missing or mismatched ADB / JPEG server")


def doctor(cards):
    print("Python", sys.version.split()[0], "OpenVINO", version("openvino"),
          "CRBAB", version("ClashRoyaleBuildABot"), "ADB", install.installed_adb_version(),
          "PyAV", version("av"))
    print(f"SHA-256 OK: {len(install.MODEL_FILES)} files in {install.MODELS_DIR}")
    server = scrcpy.verify_server_binary()
    print(f"SHA-256 OK: {server.name} in {server.parent}")
    with closing(StateReader(cards)) as reader:
        for name in install.MODEL_FILES:
            if name.endswith(".xml"):
                model = openvino_model.load(str(Path(install.MODELS_DIR) / name))
                results = model.run_all(np.zeros((1, *model.input_size, 3), np.uint8))
                if not results or not all(np.isfinite(v).all() for v in results.values()):
                    raise RuntimeError(f"Invalid output from {name}")
                print("CPU inference OK", name, model.input_size)
        blank = np.zeros((*INPUT[::-1], 3), np.uint8)
        state = reader.run(blank)
        if state is None or state.screen != ScreenName.UNKNOWN:
            raise RuntimeError("Blank frame must be UNKNOWN")
        print("StateReader OK: blank -> unknown. No device used.")


def record(args, config, cards):
    metadata = {
        "engine_commit": (ROOT / "engine.lock").read_text().strip(),
        "crbab": version("ClashRoyaleBuildABot"), "models": install.MODEL_FILES,
        "client": args.client, "expected_language": config[args.client]["language"],
        "observed_language": None, "configured_deck": config["deck"],
        "observed_deck": None, "frame_size": INPUT, "source": args.command,
        "policy": args.policy, "shadow_policy": args.shadow_policy,
        "firstlight_decode": {"sample": args.sample, "seed": args.seed},
        "firstlight_variant": args.firstlight_variant if "firstlight" in (args.policy, args.shadow_policy) else None,
        "purpose": "diagnostic", "native_frames": False,
    }
    if args.command == "capture":
        profile = config[args.client]
        expected = args.package or profile["package"]
        display = device.probe(args.serial)
        device.validate(display, args.client, expected, config["official"]["package"], args.backend)
        metadata["display"] = asdict(display)
        metadata["version_name"] = device.package_version(args.serial, expected)
        metadata["target_fps"] = args.fps
        metadata["backend"] = args.backend
        if args.backend == "png":
            size = tuple(map(int, display.size.split("x")))
            metadata.update(native_frames=args.keep_native, source_size=size,
                            transform="opencv_inter_area_full_frame",
                            opencv=cv2.__version__)
            source = device.png_stream(args.serial, expected, args.seconds, args.fps,
                                       expected_size=size, keep_native=args.keep_native)
        elif args.backend == "scrcpy":
            size = tuple(map(int, display.size.split("x")))
            metadata.update(native_frames=args.keep_native, source_size=size,
                            transform="scrcpy_h264_opencv_inter_area",
                            scrcpy_version=scrcpy.SCRCPY_VERSION,
                            scrcpy_server_sha256=scrcpy.SCRCPY_SERVER_SHA256,
                            scrcpy_bitrate=args.bitrate,
                            pyav=version("av"),
                            opencv=cv2.__version__)
            source = device.scrcpy_stream(args.serial, expected, args.seconds, args.fps,
                                          bitrate=args.bitrate, keep_native=args.keep_native)
        else:
            metadata["transform"] = "crbab_jpeg_server"
            source = device.stream(args.serial, expected, args.seconds, args.fps)
    else:
        source = replay(args.path)
    layout_name = args.layout
    fallback_timer = False
    if layout_name == "auto":
        if args.command == "capture":
            layout_name = "mumu" if args.backend in {"scrcpy", "png"} else "upstream"
        else:
            sibling = (args.path.parent if args.path.is_dir() else args.path.parent.parent) / "manifest.json"
            if sibling.is_file():
                saved = json.loads(sibling.read_text(encoding="utf-8"))
                layout_name = saved.get("layout", "mumu")
            else:
                layout_name = "mumu"
                fallback_timer = True
    profile = layout.get_profile(layout_name)
    metadata["layout"] = profile.name
    review_enabled = args.client == "nulls" and metadata["expected_language"] == "en"
    detector = ButtonDetector() if review_enabled else None
    metadata["lobby_review_shifts"] = lobby.SHIFTS if review_enabled else []
    with ExitStack() as stack:
        primary = stack.enter_context(closing(Session(make_policy(
            args.policy, config["deck"], args.firstlight_variant, sample=args.sample, seed=args.seed,
        ))))
        if args.policy in ("katacr", "firstlight"):
            metadata["checkpoint_sha256"] = primary.policy.bridge.fingerprint
        comparison = None
        if args.shadow_policy:
            comparison = stack.enter_context(closing(Session(make_policy(
                args.shadow_policy, config["deck"], args.firstlight_variant, sample=args.sample, seed=args.seed,
            ))))
            if args.shadow_policy in ("katacr", "firstlight"):
                metadata["shadow_checkpoint_sha256"] = comparison.policy.bridge.fingerprint
        reader = stack.enter_context(closing(CalibratedStateReader(
            cards, profile, allow_upstream_timer_fallback=fallback_timer, replay=args.command == "replay"
        )))
        stack.enter_context(closing(source))
        recorder = stack.enter_context(closing(Recorder(args.out, metadata, args.overlay_every)))
        print("Recording", recorder.path, flush=True)
        valid = 0
        for frame_no, (rgb, received, captured, origin, native) in enumerate(source):
            if (args.command == "replay" and captured is None
                    and "firstlight" in (args.policy, args.shadow_policy)):
                captured = frame_no / args.replay_fps
            original = reader.run(rgb, captured_s=captured)
            state = lobby.review(rgb, original, detector)
            elapsed_ms = (time.monotonic_ns() - received) / 1e6
            feature_rgb = rgb
            if native and "katacr" in (args.policy, args.shadow_policy):
                feature_rgb = cv2.imdecode(np.frombuffer(native, np.uint8), cv2.IMREAD_COLOR_RGB)
            obs = Observation(recorder.count + 1, state, captured, feature_rgb)
            recorder.record(rgb, state, native_png=native, host_received_ns=received, device_capture_s=captured,
                            origin=origin, perception_ms=round(elapsed_ms, 2),
                            upstream_screen=original.screen.value if original else "error",
                            lobby_review_applied=state is not original,
                            proposal=primary.step(obs),
                            shadow_proposal=comparison.step(obs) if comparison else None)
            valid += state is not None
        print(f"Read {valid}/{recorder.count} frames. No actions sent.")
        if valid == 0:
            raise RuntimeError("No frames decoded successfully")
        print(f"Screens: {dict(recorder.screens)}, adjacent repeats: {recorder.repeats}")
        if recorder.screens["unknown"] == valid:
            print("No recognized game UI. Check the game is loaded and inspect frames/.")


def run_match(args, config, cards):
    profile_cfg = config[args.client]
    expected = args.package or profile_cfg["package"]
    display = device.probe(args.serial)
    device.validate(display, args.client, expected, config["official"]["package"], "scrcpy")
    layout_name = "mumu" if args.layout == "auto" else args.layout
    prof = layout.get_profile(layout_name)
    metadata = {
        "engine_commit": (ROOT / "engine.lock").read_text().strip(),
        "crbab": version("ClashRoyaleBuildABot"),
        "models": install.MODEL_FILES,
        "client": args.client,
        "expected_language": profile_cfg["language"],
        "observed_language": None,
        "configured_deck": config["deck"],
        "observed_deck": None,
        "frame_size": INPUT,
        "source": "run",
        "policy": args.policy, "shadow_policy": args.shadow_policy,
        "firstlight_decode": {"sample": args.sample, "seed": args.seed},
        "firstlight_variant": args.firstlight_variant if "firstlight" in (args.policy, args.shadow_policy) else None,
        "purpose": "m3_shadow" if args.shadow_policy else "m2_closed_loop",
        "native_frames": args.keep_native,
        "native_scope": "in_game" if args.keep_native else None,
        "kata_features": FEATURE_VERSION if "katacr" in (args.policy, args.shadow_policy) else None,
        "input_enabled": True,
        "display": asdict(display),
        "version_name": device.package_version(args.serial, expected),
        "target_fps": args.fps,
        "backend": "scrcpy",
        "layout": prof.name,
        "source_size": tuple(map(int, display.size.split("x"))),
        "transform": "scrcpy_h264_opencv_inter_area",
        "scrcpy_version": scrcpy.SCRCPY_VERSION,
        "scrcpy_server_sha256": scrcpy.SCRCPY_SERVER_SHA256,
        "scrcpy_bitrate": args.bitrate,
        "pyav": version("av"),
        "opencv": cv2.__version__,
        "max_games": args.max_games,
        "max_seconds": args.max_seconds,
        "auto_start": not args.no_auto_start,
    }
    review_enabled = args.client == "nulls" and metadata["expected_language"] == "en"
    detector = ButtonDetector() if review_enabled else None
    metadata["lobby_review_shifts"] = lobby.SHIFTS if review_enabled else []

    runner_cfg = RunnerConfig(
        expected_package=expected,
        max_games=args.max_games,
        max_seconds=args.max_seconds,
        fps=args.fps,
        play_action_delay_s=args.play_timeout,
        auto_start=not args.no_auto_start,
        keep_native=args.keep_native,
    )
    # Start and warm up models before attaching to a device. Transfer ownership
    # only after all constructors succeed. MatchRunner closes resources on exit.
    with ExitStack() as stack:
        policy = stack.enter_context(closing(make_policy(
            args.policy, config["deck"], args.firstlight_variant,
            allow_experimental=args.allow_experimental, sample=args.sample, seed=args.seed,
        )))
        if args.policy in ("katacr", "firstlight"):
            metadata["checkpoint_sha256"] = policy.bridge.fingerprint
        comparison = None
        with ExitStack() as initializing:
            if args.shadow_policy:
                secondary = initializing.enter_context(closing(make_policy(
                    args.shadow_policy, config["deck"], args.firstlight_variant, sample=args.sample, seed=args.seed,
                )))
                if args.shadow_policy in ("katacr", "firstlight"):
                    metadata["shadow_checkpoint_sha256"] = secondary.bridge.fingerprint
            recorder = stack.enter_context(closing(Recorder(args.out, metadata, args.overlay_every)))
            if args.shadow_policy:
                comparison = stack.enter_context(closing(Shadow(secondary, recorder.path / "shadow.jsonl")))
                initializing.pop_all()
        reader = stack.enter_context(closing(CalibratedStateReader(cards, prof)))
        dev = stack.enter_context(closing(scrcpy.ScrcpyDevice(
            args.serial, max_fps=args.fps, bitrate=args.bitrate, read_only=False)))
        print("Running session", recorder.path, flush=True)
        runner = MatchRunner(
            device=dev,
            state_reader=reader,
            policy=policy, shadow=comparison,
            profile=prof,
            recorder=recorder,
            config=runner_cfg,
            foreground_check=lambda: device.foreground(args.serial),
            lobby_detector=detector,
        )
        stack.pop_all()
    result = runner.run()
    print(json.dumps(asdict(result), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "clients.toml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Verify weights and run CPU inference offline")
    probe = sub.add_parser("probe", help="Read the foreground package, SDK and display")
    live = sub.add_parser("capture", help="Sample a manually operated Android session")
    auto = sub.add_parser("run", help="Run a match with device input enabled")
    offline = sub.add_parser("replay", help="Read a PNG/JPEG or a sorted frame folder")
    offline.add_argument("path", type=Path)
    offline.add_argument("--replay-fps", type=int, choices=range(1,61), default=5, metavar="FPS")
    evaluation = sub.add_parser("evaluate", help="Compare policies on indexed observations, no device")
    evaluation.add_argument("index", type=Path)
    evaluation.add_argument("--out", type=Path, default=ROOT / "runs")
    for p in (live, auto, offline, evaluation):
        p.add_argument("--deck", help="Named preset in [decks] (default: top-level deck)")
        p.add_argument("--sample", action="store_true", help="Sample from the FirstLight policy")
        p.add_argument("--seed", type=int, default=42, help="FirstLight per-match sampling seed")
        p.add_argument("--firstlight-variant", choices=("general", "active_il"), default="general")
        p.add_argument("--policy", choices=("crbab", "scoring", "katacr", "firstlight"), default="crbab")
        p.add_argument("--shadow-policy", choices=("crbab", "scoring", "katacr", "firstlight"))
    for p in (probe, live, auto):
        p.add_argument("--serial", required=True)
    for p in (live, auto, offline):
        p.add_argument("--out", type=Path, default=ROOT / "runs")
        p.add_argument("--client", choices=("nulls", "official"), default="nulls")
        p.add_argument("--layout", choices=("auto", "mumu", "upstream"), default="auto")
        p.add_argument("--overlay-every", type=int, default=5)
    for p in (live, auto):
        p.add_argument("--package")
        p.add_argument("--bitrate", type=int, default=4_000_000,
                       help="H.264 video bitrate in bps (scrcpy backend)")
    live.add_argument("--backend", choices=("scrcpy", "jpeg", "png"), default="scrcpy")
    live.add_argument("--keep-native", action="store_true",
                      help="Save native-resolution PNGs alongside model inputs (png/scrcpy backends)")
    live.add_argument("--seconds", type=int, default=30)
    live.add_argument("--fps", type=int, default=10)
    auto.add_argument("--max-games", type=int, default=1)
    auto.add_argument("--keep-native", action="store_true",
                      help="Store original decoded RGB as PNG during battle only")
    auto.add_argument("--max-seconds", type=int, default=420)
    auto.add_argument("--fps", type=int, default=5)
    auto.add_argument("--play-timeout", type=float, default=2.5)
    auto.add_argument("--no-auto-start", action="store_true",
                      help="Do not click Battle in lobby; start battle manually (e.g., Training Camp)")
    auto.add_argument("--allow-experimental", action="store_true",
                      help="Explicitly unlock experimental policies (e.g. FirstLight) for live control")
    args = parser.parse_args()
    if not 0 <= getattr(args, "seed", 0) < 2**64:
        parser.error("--seed must be an unsigned 64-bit integer")
    if getattr(args, "sample", False) and "firstlight" not in (args.policy, args.shadow_policy):
        parser.error("--sample requires a FirstLight policy")
    if args.command == "run" and args.policy == "firstlight" and not args.allow_experimental:
        parser.error("FirstLight is read-only by default. Pass --allow-experimental to unlock live control, or use --shadow-policy firstlight")
    for key in ("policy", "shadow_policy"):
        if getattr(args, key, None) == "scoring":
            setattr(args, key, "crbab")
    if getattr(args, "shadow_policy", None) and args.policy == args.shadow_policy:
        parser.error("Choose distinct primary and shadow policies")
    if "katacr" in (getattr(args, "policy", None), getattr(args, "shadow_policy", None)):
        if getattr(args, "layout", None) == "upstream":
            parser.error("KataCR bar calibration requires the MuMu full-screen layout")
    if args.command == "capture" and args.keep_native and args.backend not in {"png", "scrcpy"}:
        parser.error("Native frames require --backend png or --backend scrcpy")
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    if args.command == "probe":
        print(json.dumps(asdict(device.probe(args.serial))))
        return
    if getattr(args, "overlay_every", 1) < 1 or not 1 <= getattr(args, "fps", 1) <= 60:
        parser.error("Use --overlay-every >= 1 and --fps 1..60")
    if not 1 <= getattr(args, "seconds", 1) <= 1800:
        parser.error("Use --seconds 1..1800")
    config = tomllib.loads(args.config.read_text(encoding="utf-8-sig"))
    if getattr(args, "deck", None):
        if args.deck not in config.get("decks", {}):
            parser.error(f"Unknown deck: {args.deck}")
        config["deck"] = config["decks"][args.deck]
    cards = load_deck(config)
    if "katacr" in (getattr(args, "policy", None), getattr(args, "shadow_policy", None)):
        from .kata_adapter import DECK
        if set(config["deck"]) != DECK:
            parser.error("KataCR 003 requires ordinary Hog 2.6")
    if args.command == "evaluate":
        from .evaluation import evaluate
        evaluate(args, config["deck"])
        return
    verify_assets()
    if args.command == "doctor":
        doctor(cards)
    elif args.command == "run":
        run_match(args, config, cards)
    else:
        record(args, config, cards)


if __name__ == "__main__":
    main()
