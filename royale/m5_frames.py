"""Re-read M5 native battle images once, with no Android connection."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from clashroyalebuildabot import Cards, ScreenName
from loguru import logger

from .recorder import observation
from .scrcpy import downscale_rgb
from .state_adapter import CalibratedStateReader

ROOT = Path(__file__).resolve().parents[1] / "runs"
GAMES = (
    "20261216T235530Z-4ba0fda6",
    "20261216T235947Z-e6fb1736",
    "20261217T043001Z-142cdf7a",
    "20261217T071119Z-be415e80",
    "20261217T071717Z-9280313b",
)


HOLDOUT = ("20261217T150611Z-bdcb24ef", "20261217T151008Z-0cb924fe")


def native(game, row):
    data = (ROOT / game / row["native_image"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["native_sha256"]:
        raise ValueError(f"Damaged native image {game}/{row['frame_id']}")
    rgb = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR_RGB)
    if rgb is None or rgb.shape != (1280, 720, 3):
        raise ValueError(row["native_image"])
    return rgb


def deck(game):
    return json.loads((ROOT / game / "manifest.json").read_text(encoding="utf8"))["configured_deck"]


def prepare(game, output):
    last = None
    pending = None
    count = missed = 0
    path = output / (game + ".jsonl")
    tmp = path.with_suffix(".tmp")
    with (
        closing(CalibratedStateReader([Cards.by_name(n) for n in deck(game)], replay=True)) as reader,
        tmp.open("w") as log,
    ):
        for line in (ROOT / game / "events.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if row["state"]["screen"] != "in_game":
                continue
            pts = row["device_capture_s"]
            if last is not None and pts <= last:
                raise ValueError("Non-increasing capture time")
            last = pts
            state = reader.read_at(downscale_rgb(native(game, row)), pts)
            event = row.get("play_event") or {}
            receipt = None
            if event and pending:
                if event["kind"] == "confirmed" and event["card"] == pending["card"]:
                    receipt = [pending[k] for k in ("hand_index", "tile_x", "tile_y")]
                    reader.record_play(Cards.by_name(event["card"]), *receipt[1:], pts)
                pending = None
            if (row.get("action") or {}).get("kind") == "play":
                pending = row["action"]
            if state is None or state.screen != ScreenName.IN_GAME:
                missed += 1
                continue
            item = {k: row[k] for k in ("frame_id", "device_capture_s", "native_image", "native_sha256")}
            item.update(state=observation(state), confirmed=receipt)
            log.write(json.dumps(item, allow_nan=False) + "\n")
            count += 1
    tmp.replace(path)
    print(game, count, "battle frames, missed", missed, flush=True)


if __name__ == "__main__":
    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Include the two FirstLight games")
    parser.add_argument("--output", type=Path, help="Write a separate replay set without replacing the baseline")
    args = parser.parse_args()
    output = args.output or ROOT / ("m52_verified_frames" if args.extended else "m5_frames")
    output.mkdir(exist_ok=True)
    for game in GAMES + (HOLDOUT if args.extended else ()):
        prepare(game, output)
