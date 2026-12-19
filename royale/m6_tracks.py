"""Trace two levels of identity assignment on M6 diagnostic games, offline only."""

from collections import Counter
from contextlib import closing

import cv2
from clashroyalebuildabot import Cards, ScreenName
from loguru import logger

from .m5_frames import deck, native
from .m6_sample import DEV, OUT, RUNS, records, write
from .scrcpy import downscale_rgb
from .state_adapter import CalibratedStateReader


def pair_tracks(state, tracker):
    """Match the order of CRBAB's UnitTracker.update, validating it at runtime."""
    result = []
    for ally, group in ((True, state.allies), (False, state.enemies)):
        active = [
            track
            for track in tracker.tracks
            if track.ally == ally and tracker._reported(track)
        ]
        for track, unit in zip(active, group, strict=True):
            position = track.detection(unit.unit).position
            if (position.tile_x, position.tile_y, position.conf) != (
                unit.position.tile_x,
                unit.position.tile_y,
                unit.position.conf,
            ):
                raise ValueError("Unit order mismatch")
            result.append(track.id)
    if len(set(result)) != len(result):
        raise ValueError("Duplicate ID")
    return result


def replay(game):
    pending = None
    log = []
    with closing(
        CalibratedStateReader([Cards.by_name(n) for n in deck(game)], replay=True)
    ) as reader:
        for row in records(game):
            pts = row["device_capture_s"]
            state = reader.read_at(downscale_rgb(native(game, row)), pts)
            event = row.get("play_event") or {}
            if event and pending:
                if event["kind"] == "confirmed" and event["card"] == pending["card"]:
                    reader.record_play(
                        Cards.by_name(event["card"]),
                        pending["tile_x"],
                        pending["tile_y"],
                        pts,
                    )
                pending = None
            if (row.get("action") or {}).get("kind") == "play":
                pending = row["action"]
            if state is None or state.screen != ScreenName.IN_GAME:
                continue
            ids = pair_tracks(state, reader.unit_tracker)
            units = [
                {
                    "track": key,
                    "local": unit.entity_id,
                    "name": unit.name,
                    "enemy": unit.enemy,
                    "x": unit.x,
                    "y": unit.y,
                    "hp": unit.hp_source,
                }
                for key, unit in zip(ids, state.vision.units, strict=True)
            ]
            log.append({"frame_id": row["frame_id"], "pts": pts, "units": units})
    return log


def consistency(log):
    counts = Counter()
    previous = {}
    last = None
    for row in log:
        if last is not None and not 0 < row["pts"] - last <= 0.35:
            previous = {}
        current = {u["track"]: u for u in row["units"]}
        for key in current.keys() & previous.keys():
            a, b = previous[key], current[key]
            if a["enemy"] != b["enemy"]:
                counts["changed_side"] += 1
                continue
            counts["linked"] += 1
            if a["local"] != b["local"]:
                counts["split"] += 1
                counts["rename" if a["name"] != b["name"] else "same_name"] += 1
        previous, last = current, row["pts"]
    return counts


if __name__ == "__main__":
    cv2.setNumThreads(1)
    logger.remove()
    total = Counter()
    for suffix in reversed(DEV):
        (game,) = RUNS.glob("20*-" + suffix)
        log = replay(game.name)
        write(OUT / "tracks" / (game.name + ".jsonl"), log)
        counts = consistency(log)
        total.update(counts)
        print(game.name, len(log), counts, flush=True)
    print(total)
