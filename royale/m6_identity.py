"""Measure identity continuity on frozen detections with no Android or policy."""

from collections import Counter
from types import SimpleNamespace

import cv2
from clashroyalebuildabot.game.units import Position, UnitDetection, Units

from .m6_sample import DEV, OUT, RUNS, read, write
from .m6_tracks import consistency
from .tracking import EntityTracker


def state_from(units):
    def group(side):
        return [
            UnitDetection(Units.by_name(u["name"]), Position(1.0, u["x"], u["y"]))
            for u in units
            if u["enemy"] == side
        ]

    return SimpleNamespace(allies=group(False), enemies=group(True))


def compare(game):
    history = read(OUT / "tracks" / (game + ".jsonl"))
    before = consistency(history)
    routed = EntityTracker()
    activity = Counter()
    old_sources, new_sources = {}, {}
    for frame in history:
        units = frame["units"]
        if not units:
            routed.update(state_from([]), None, frame["pts"], source_ids=[])
            continue
        image = cv2.imread(
            str(RUNS / game / f"frames/{frame['frame_id']:06d}.png"),
            cv2.IMREAD_COLOR_RGB,
        )
        if image is None or image.shape != (652, 368, 3):
            raise ValueError((game, frame["frame_id"]))
        keys = [u["track"] for u in units]
        measured = routed.update(
            state_from(units), image, frame["pts"], source_ids=keys
        )
        for old, new in zip(units, measured, strict=True):
            for kind, memo, local, hp in [
                ("old", old_sources, old["local"], old["hp"]),
                ("new", new_sources, new.entity_id, new.hp_source),
            ]:
                activity[kind + "_" + hp] += 1
                if hp == "rgb":
                    memo[local] = old["track"]
                elif hp == "cache" and memo.get(local) != old["track"]:
                    activity[kind + "_cross_track_cache"] += 1
            old["previous_local"] = old["local"]
            old["local"] = new.entity_id
            old["new_hp"] = new.hp_source
    after = consistency(history)
    write(OUT / "routed" / (game + ".jsonl"), history)
    return {"game": game, "before": before, "after": after, "activity": activity}


if __name__ == "__main__":
    cv2.setNumThreads(1)
    results = []
    for suffix in reversed(DEV):
        (game,) = RUNS.glob("20*-" + suffix)
        result = compare(game.name)
        results.append(result)
        print(result, flush=True)
    write(OUT / "identity.jsonl", results)
