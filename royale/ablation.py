"""Paired offline comparisons. The runner and input transport are never created."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from loguru import logger
from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play, affordable_hand

from .evaluation import game_stream, load_index, restore, summary
from .kata_adapter import Bridge, FEATURE_VERSION, KataPolicy, decode
from .layout import get_profile
from .state_adapter import CalibratedCardDetector
from .policies import Decision, Observation, Receipt, Session, review


class SlotControl(KataPolicy):
    """Offline only. Reorder the four slots along with their confirmed history."""

    def feedback(self, receipt):
        p = receipt.play
        super().feedback(Receipt(receipt.frame, Play(3-p.hand_index, p.tile_x, p.tile_y), receipt.status))

    def observe(self, obs):
        import dataclasses
        s = obs.state
        inverse = dataclasses.replace(s, cards=[s.cards[0], *reversed(s.cards[1:])],
                                      ready=[3-i for i in s.ready])
        super().observe(dataclasses.replace(obs, state=inverse))
        # Return the corresponding original slot so all checks use actual cards.
        d = self.decision
        d.details["raw"][0] = 5-d.details["raw"][0]
        if d.play is not None:
            self.decision = Decision(dataclasses.replace(d.play, hand_index=3-d.play.hand_index),
                                     d.details)


def read_rgb(root, row, source):
    key = "native_image" if source == "native" else "image"
    payload = (root / row[key]).read_bytes()
    if key == "native_image" and hashlib.sha256(payload).hexdigest() != row["native_sha256"]:
        raise ValueError(f"Native hash mismatch at {row['frame_id']}")
    rgb = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR_RGB)
    if rgb is None or rgb.shape[:2] != ((1280, 720) if key == "native_image" else (652, 368)):
        raise ValueError("Unexpected RGB frame dimensions")
    return rgb


def recorded_stream(events, excluded):
    pending = None
    for row in events:
        if row["state"]["screen"] != "in_game":
            pending = None
            continue
        event = row.get("play_event")
        receipt = None
        if pending and event:
            receipt = Receipt(row["frame_id"], pending, event["kind"])
            pending = None
        yield row, receipt
        a = row.get("action")
        if a and a["kind"] == "play" and row["frame_id"] not in excluded:
            pending = Play(a["hand_index"], a["tile_x"], a["tile_y"])


def sessions(path):
    if path.is_file():
        index, manifest, events, _ = load_index(path)
        root = path.parent.parent / index["source_session"]
        return root, manifest, [(g["game_id"], list(game_stream(g, events)), set(g["excluded_frames"]))
                                for g in index["games"]]
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    events = [json.loads(l) for l in (path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    groups = {}
    for row in events:
        groups.setdefault(row["games_completed"] + 1, []).append(row)
    result = []
    for gid, group in groups.items():
        submitted = [r["frame_id"] for r in group if (r.get("action") or {}).get("kind") == "play"]
        confirmed = sum((r.get("play_event") or {}).get("kind") in ("confirmed", "timeout") for r in group)
        excluded = set()
        if confirmed != len(submitted):
            pending = None
            for r in group:
                event = r.get("play_event")
                if event and pending is not None:
                    if event["kind"] == "unresolved":
                        excluded.add(pending)
                    pending = None
                if (r.get("action") or {}).get("kind") == "play":
                    pending = r["frame_id"]
            if pending is not None:
                excluded.add(pending)
        stream = list(recorded_stream(group, excluded))
        if stream:
            result.append((gid, stream, excluded))
    return path, manifest, result


def metric(rows, key):
    out = summary(rows, key)
    out["ice_pair"] = out["cards"]["ice_spirit"] + out["cards"]["ice_golem"]
    out["ice_share"] = out["ice_pair"] / out["legal"] if out["legal"] else None
    return out


def opportunity_report(rows):
    """Keep repeated waits from looking like independent card choices."""
    every_slot = []
    first = []
    previous = None
    for r in rows:
        item = r["original"]
        if item["kind"] != "play":
            previous = None
            continue
        if r["affordable_slots"] == 4:
            every_slot.append(r)
        choice = r["game"], item["card"]
        if previous != choice:
            first.append(r)
        previous = choice
    def stats(subset):
        hits = sum(r["original"]["card"] in ("ice_golem", "ice_spirit") for r in subset)
        return {"n": len(subset), "ice": hits,
                "share": hits / len(subset) if subset else None}
    return {"all_four_affordable": stats(every_slot), "collapse_consecutive": stats(first)}


def compare(path, output, variants):
    root, manifest, games = sessions(path)
    if not games:
        raise ValueError("No battle observations")
    output.mkdir(parents=True, exist_ok=False)
    print("Results", output, flush=True)
    result = {}
    with closing(Bridge()) as bridge:
        metadata = {"source": root.name, "variants": variants, "policy": "katacr",
                    "checkpoint": bridge.fingerprint, "device": bridge.info["device"],
                    "input_enabled": False, "features": FEATURE_VERSION}
        (output / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        for name in variants:
            detector = None
            if name == "preview":
                detector = CalibratedCardDetector(
                    [Cards.by_name(c) for c in manifest["configured_deck"]],
                    get_profile(manifest["layout"]))
            source = ("native" if manifest.get("native_frames") else "model")
            if name == "lowres":
                source = "model"
            if name == "zero":
                source = "none"
            model = SlotControl if name == "reverse" else KataPolicy
            policy = model(manifest["configured_deck"], bridge,
                                bars=name != "zero", center_shift=int(name == "center"),
                                fixed_rtg=name == "fixed", align=name != "unaligned")
            session = Session(policy)
            rows = []
            counts = Counter()
            with (output / (name + ".jsonl")).open("x", encoding="utf-8") as log:
                for gid, stream, excluded in games:
                    session.start(gid)
                    if detector is not None:
                        detector.reset()
                    deferred = None
                    for i, (row, receipt) in enumerate(stream):
                        if name == "stride2" and i % 2:
                            if receipt:
                                deferred = receipt
                            continue
                        fid = row["frame_id"]
                        rgb = None if name == "zero" else read_rgb(root, row, source)
                        state = restore(row["state"])
                        if detector is not None:
                            cards, ready = detector.run(read_rgb(root, row, "model"))
                            if cards[1:] != state.cards[1:] or ready != state.ready:
                                raise ValueError(f"Preview control changed hand or readiness at frame {fid}")
                            counts["preview_changed"] += int(cards[0] != state.cards[0])
                            counts["preview_empty"] += int(cards[0] is None)
                            state.cards[0] = cards[0]
                        obs = Observation(fid, state, row["device_capture_s"], rgb)
                        if deferred and receipt:
                            counts["overlap"] += 1
                        calibrated = session.step(obs, receipt or deferred)
                        deferred = None
                        raw = calibrated["raw"]
                        original = review(state, Decision(decode(raw, state.elixir)))
                        immediate = review(state, Decision(
                            Play(raw[0]-1, raw[1], 31-raw[2]) if raw[3] == 0 or state.elixir == 10 else None))
                        for item in (original, immediate):
                            item["policy_ms"] = calibrated["policy_ms"]
                        record = dict(frame=fid, game=gid, source=source, every_other=(i%2 == 0),
                                      preview=state.cards[0].name if state.cards[0] else None,
                                      affordable_slots=len(affordable_hand(state)),
                                      original=original, calibrated=calibrated, immediate=immediate,
                                      excluded=fid in excluded)
                        log.write(json.dumps(record, allow_nan=False) + "\n")
                        if fid in excluded:
                            continue
                        rows.append(record)
                        counts.update(calibrated["bars"])
                        if calibrated.get("correction"):
                            counts[calibrated["correction"]] += 1
                        if sum(calibrated["bars"].values()):
                            counts["frames_with_bars"] += 1
                    session.end("end")
                    log.flush()
            report = {k: metric(rows, k) for k in ("original", "calibrated", "immediate")}
            report["paired_stride"] = metric([r for r in rows if r["every_other"]], "original")
            report["counts"] = counts
            report["opportunities"] = opportunity_report(rows)
            report["source"] = source
            report["per_game"] = {gid: metric([r for r in rows if r["game"] == gid], "original")
                                  for gid, _, _ in games}
            result[name] = report
            print(name, len(rows), counts, report["original"]["ice_share"], flush=True)
            (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--variants", nargs="+", choices=["bars", "zero", "fixed", "center", "stride2", "lowres", "unaligned", "reverse", "preview"],
                        default=["bars", "zero", "fixed", "center", "stride2"])
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    logger.remove()
    directory = datetime.now(timezone.utc).strftime("ablation-%Y%m%dT%H%M%SZ-") + uuid4().hex[:6]
    compare(args.source, args.out / directory, args.variants)
