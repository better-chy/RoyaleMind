"""Causal, device-free policy comparison on recorded observations, split by game."""
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import math
import random
from uuid import uuid4

import numpy as np
import cv2
from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play
from clashroyalebuildabot.game import ScreenName, State
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.towers import Towers, Tower
from clashroyalebuildabot.game.units import UnitDetection, Units, Position

from .kata_adapter import FEATURE_VERSION
from .policies import Observation, Receipt, Session, make_policy


def restore(s):
    def army(key):
        return [UnitDetection(Units.by_name(u["name"]), Position(u["conf"], u["tile_x"], u["tile_y"]))
                for u in s[key]]

    towers = Towers(**{k: Tower(t["hp"] if t["hp"] is not None else math.inf, t["level"] or 0)
                       for k, t in s["towers"].items()})
    cards = [Cards.by_name(c) if c else None for c in [s["next_card"], *s["hand"]]]
    state = State(army("allies"), army("enemies"), s["elixir"], towers,
                 Timer(s["time_left"] if s["time_left"] is not None else math.inf, s["overtime"]),
                 cards, s["ready"], ScreenName.IN_GAME,
                 [Cards.by_name(c) for c in s["opponent_cards"]])
    if "vision" in s:
        from .vision import GameState
        state.vision = GameState.restore(s["vision"])
    return state


def percentile(values):
    if not values:
        return None
    return dict(zip(("p50", "p95", "max"), np.percentile(values, [50, 95, 100]).round(3).tolist()))


def summary(rows, policy):
    items = [r[policy] for r in rows if r.get(policy) is not None and not r[policy].get("skipped")]
    attempted = [i for i in items if i["kind"] in ("play", "rejected")]
    legal = [i for i in attempted if i["kind"] == "play"]
    affordable = sum(i["affordable"] for i in attempted)
    occupied = sum(i["card"] is not None for i in attempted)
    return {
        "frames": len(items), "attempts": len(attempted), "legal": len(legal),
        "legal_per_frame": len(legal)/len(items) if items else None,
        "affordable": affordable, "occupied_slots": occupied,
        "affordable_per_occupied": affordable/occupied if occupied else None,
        "affordable_per_attempt": affordable/len(attempted) if attempted else None,
        "legal_per_attempt": len(legal)/len(attempted) if attempted else None,
        "rejections": Counter(i["reason"] for i in attempted if i["kind"] == "rejected"),
        "cards": Counter(i["card"] for i in legal),
        "tiles": Counter(f"{i['tile_x']},{i['tile_y']}" for i in legal),
        "own_half": sum(i["tile_y"] < 16 for i in legal),
        "policy_ms": percentile([i["policy_ms"] for i in items]),
        "forward_ms": percentile([i["forward_ms"] for i in items if "forward_ms" in i]),
        "missing": sum_counters(i.get("missing", {}) for i in items),
        "outside_350ms": sum(i["policy_ms"] > 350 for i in items),
        "delay": Counter(i["raw"][3] for i in items if "raw" in i),
    }


def sum_counters(entries):
    total = Counter()
    for entry in entries:
        total.update(entry)
    return total


def load_index(path):
    index = json.loads(path.read_text(encoding="utf-8-sig"))
    source = path.parent.parent / index["source_session"]
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    events = [json.loads(l) for l in (source / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(events) != index["total_frames"] or any(e["frame_id"] != i for i, e in enumerate(events, 1)):
        raise ValueError("Index and source frames disagree")
    if len(index["games"]) != index["games_count"] or manifest["session_id"] != index["source_session"]:
        raise ValueError("Wrong source session")
    samples = {}
    for line in (path.parent / "representative_150.jsonl").read_text(encoding="utf-8-sig").splitlines():
        sample = json.loads(line)
        fid = sample["frame_id"]
        event = events[fid-1]
        copy = path.parent / sample["sample_image"]
        if (fid in samples or sample["screen"] != event["state"]["screen"]
                or sample["source_image"] != event["image"]
                or copy.read_bytes() != (source / event["image"]).read_bytes()):
            raise ValueError(f"Sample mismatch at {fid}")
        samples[fid] = sample
    return index, manifest, events, samples


def game_stream(game, events):
    """Resolve confirmations before current-frame submissions. Never peek at a future hand."""
    pending = None
    last_pts = None
    submitted = confirmed = count = 0
    excluded = set(game["excluded_frames"])
    for row in events[game["start_frame"]-1:game["end_frame"]]:
        if row["state"]["screen"] != "in_game":
            continue
        fid = row["frame_id"]
        pts = row["device_capture_s"]
        if last_pts is not None and pts <= last_pts:
            raise ValueError(f"Non-increasing device PTS at {fid}")
        last_pts = pts
        receipt = None
        event = row.get("play_event")
        if event:
            if pending is None or pending[1] != event["card"]:
                raise ValueError(f"Unpaired play event at {fid}")
            receipt = Receipt(fid, pending[0], event["kind"])
            confirmed += event["kind"] == "confirmed"
            pending = None
        count += 1
        yield row, receipt
        action = row.get("action")
        if action and action["kind"] == "play":
            submitted += 1
            if fid not in excluded:
                if pending is not None:
                    raise ValueError(f"Overlapping plays at {fid}")
                pending = (Play(action["hand_index"], action["tile_x"], action["tile_y"]), action["card"])
    if pending or (submitted, confirmed, count) != (
            game["actions_count"], game["confirmed_plays"], game["in_game_frames"]):
        raise ValueError("History counts disagree with game index")


def evaluate(args, deck):
    index, manifest, events, samples = load_index(args.index)
    if manifest["configured_deck"] != deck:
        raise ValueError("Configured deck differs from recorded deck")
    names = [args.policy] + ([args.shadow_policy] if args.shadow_policy else [])
    random.seed(42)
    output = args.out / (datetime.now(timezone.utc).strftime("m3-%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
    output.mkdir(parents=True)
    print("Offline evaluation", output, flush=True)
    rows = []
    # Protocol, model and data exceptions abort the run. No summary is published on failure.
    metadata = {"source": index["source_session"], "seed": 42, "input_enabled": False,
                "policies": names, "features": FEATURE_VERSION,
                "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
                "excluded": index["excluded_unconfirmed_frames"]}
    with ExitStack() as stack:
        sessions = {}
        for name in names:
            policy = make_policy(name, deck, getattr(args, "firstlight_variant", "general"),
                                 sample=getattr(args, "sample", False), seed=getattr(args, "seed", 42))
            session = sessions[name] = Session(policy)
            stack.callback(session.close)
            if name == "firstlight":
                metadata[name] = {**policy.bridge.info, "variant": policy.variant,
                                  "sample": policy.sample, "seed": policy.seed}
            if name == "katacr":
                metadata["katacr"] = {**policy.bridge.info, "fingerprint": policy.bridge.fingerprint}
        (output / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        log = stack.enter_context((output / "events.jsonl").open("x", encoding="utf-8"))
        for game in index["games"]:
            gid = game["game_id"]
            legacy = None
            if "firstlight" in sessions:
                from .state_adapter import CalibratedCardDetector, CalibratedTowerHPReader
                from .layout import MUMU_FULLSCREEN
                from .vision import Vision
                vision = Vision()
                legacy = (CalibratedCardDetector([Cards.by_name(n) for n in deck], MUMU_FULLSCREEN),
                          CalibratedTowerHPReader(MUMU_FULLSCREEN, clock=lambda: pts))
            for session in sessions.values():
                session.start(gid)
            for step, (row, receipt) in enumerate(game_stream(game, events), 1):
                fid = row["frame_id"]
                rgb = None
                if "katacr" in sessions or legacy is not None:
                    source = args.index.parent.parent / index["source_session"]
                    path = source / row.get("native_image", row["image"])
                    payload = path.read_bytes()
                    if "native_image" in row and hashlib.sha256(payload).hexdigest() != row["native_sha256"]:
                        raise ValueError(f"Native frame hash mismatch at {fid}")
                    rgb = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR_RGB)
                    if rgb is None:
                        raise ValueError(f"Unreadable frame {fid}")
                state = restore(row["state"])
                pts = row["device_capture_s"]
                if legacy is not None and "opponent" not in row["state"].get("vision", {}):
                    # Original indexes predate GameState. Preserve the recorded
                    # public detections and re-read hand/HP from this frame only.
                    from .scrcpy import downscale_rgb
                    image = downscale_rgb(rgb)
                    cards, towers = legacy
                    state.cards, state.ready = cards.run(image)
                    state.towers = towers.run(image)
                    state.vision = vision.snapshot(state, image, pts, cards.evidence, towers.evidence, False)
                obs = Observation(fid, state, pts, rgb)
                record = {"game": gid, "frame": fid, "pts": obs.capture_s,
                          "excluded": fid in game["excluded_frames"],
                          "confirmed": receipt is not None and receipt.status == "confirmed",
                          "sample": samples.get(fid, {}).get("reason")}
                for name, session in sessions.items():
                    record[name] = session.step(obs, receipt)
                    if (name == "katacr" and record[name] is not None
                            and record[name]["history"] != min(step, 50)):
                        raise RuntimeError(f"Unexpected history at {gid}/{fid}")
                rows.append(record)
                log.write(json.dumps(record, allow_nan=False) + "\n")
            for session in sessions.values():
                session.end("indexed_end")
            print("Game", gid, "done", len(rows), "observations", flush=True)
            log.flush()
    by_id = {row["frame"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Overlapping game ranges")
    if sorted(r["frame"] for r in rows if r["excluded"]) != sorted(metadata["excluded"]):
        raise ValueError("Inconsistent exclusion list")
    with (output / "representative.jsonl").open("x", encoding="utf-8") as out:
        for fid, sample in samples.items():
            if sample["screen"] == "in_game" and fid not in by_id:
                raise ValueError(f"Sample outside game at {fid}")
            result = by_id.get(fid, {"frame": fid, "skipped": sample["screen"]})
            if "game" in result and result["game"] != sample["game_id"]:
                raise ValueError(f"Sample belongs to a different game at {fid}")
            out.write(json.dumps(result, allow_nan=False) + "\n")
    valid = [row for row in rows if not row["excluded"]]
    def group(subset):
        return {name: summary(subset, name) for name in names}
    report = {"games": len(index["games"]), "observations": len(rows),
              "confirmed_feedback": sum(row["confirmed"] for row in rows),
              "samples_verified": len(samples), "excluded": len(rows) - len(valid),
              "all": group(valid), "representative": group([r for r in valid if r["sample"]]),
              "by_game": {g["game_id"]: group([r for r in valid if r["game"] == g["game_id"]])
                          for g in index["games"]}}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Completed", len(valid), "scored observations. No device used.")
    return output
