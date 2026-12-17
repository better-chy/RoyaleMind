"""Device-free regression on stored images. Replay taps only as counterfactual probes."""
import argparse
from collections import Counter
from types import SimpleNamespace
import json
from pathlib import Path

import cv2
import numpy as np
from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play
from clashroyalebuildabot.constants.screenshot import ELIXIR_NUMBER_BOX
from clashroyalebuildabot.detectors.elixir_reader import ElixirReader, elixir_from_bar
from clashroyalebuildabot.utils.image import crop

from .confirmation import PendingPlay
from .evaluation import percentile
from .layout import get_profile
from .state_adapter import CalibratedCardDetector, CalibratedTowerHPReader
from .vision import Vision

REFERENCE = "20261217T011013Z-61016c19"
# Fixed annotations from the two reviewed games. In particular tap 67 was a
# musketeer, even though its recorded submission AND receipt claimed skeletons.
TRUTH = {
    67: "musketeer", 69: "ice_spirit", 71: "skeletons", 104: "ice_golem",
    127: "hog_rider", 179: "the_log", 187: "ice_spirit", 200: "skeletons",
    211: "ice_golem", 266: "hog_rider", 322: "the_log", 374: "ice_spirit",
    393: "skeletons", 401: "ice_golem", 408: "hog_rider", 529: "hog_rider",
    531: "the_log", 537: "ice_spirit", 548: "ice_golem", 588: "skeletons",
    619: "hog_rider", 647: "the_log", 693: "ice_spirit", 700: "ice_golem",
    719: "skeletons", 758: "hog_rider", 815: "musketeer", 836: "ice_spirit",
    856: "ice_golem", 870: "skeletons",
}
HP = {265: 7328, 270: 6268, 310: 703, 330: 573, 350: 573, 370: 573, 390: 573, 405: 573,
      415: 27, 425: 27, 430: 27}
# Order in the native screenshots: opposing pair, then our pair, left to right.
PRINCESSES = ("left_enemy_princess", "right_enemy_princess",
              "left_ally_princess", "right_ally_princess")
PRINCESS_HP = {
    90: (4858, 4858, 4858, 4858), 150: (3340, 4858, 4858, 4858),
    200: (2833, 4858, 4858, 4858), 310: (2833, 4858, 0, 4858),
    425: (2833, 4858, 0, 4858), 550: (4858, 4858, 4858, 4858),
    650: (3788, 4858, 2905, 4858), 740: (2774, 4858, 0, 4858),
    830: (2267, 4858, 0, 4858), 875: (2267, 4858, 0, 4858),
}
# Approximate fill endpoints on 720 px originals, rounded to tenths.
METER = {90: 3.4, 100: 4.1, 110: 2.8, 150: 1.7, 160: 2.4, 170: 3.1,
         200: 2.2, 240: 2.1, 260: 3.6, 300: 2.4, 320: 3.8, 340: 3.2,
         360: 4.6, 380: 5.2, 400: 5.6}


def read_states(root, manifest):
    profile = get_profile(manifest["layout"])
    cards = CalibratedCardDetector([Cards.by_name(n) for n in manifest["configured_deck"]], profile)
    tower = CalibratedTowerHPReader(profile, clock=lambda: now)
    meter = ElixirReader()
    vision = Vision()
    games = {}
    for fid, line in enumerate((root / "events.jsonl").read_text(encoding="utf8").splitlines(), 1):
        row = json.loads(line)
        if fid != row["frame_id"]:
            raise ValueError(f"Missing or reordered frame at {fid}")
        if row["state"]["screen"] != "in_game":
            continue
        group = games.setdefault(row.get("games_completed", 0), [])
        if not group:
            cards.reset()
            tower.reset()
            vision.reset()
        now = row.get("device_capture_s")
        if now is None:
            now = row["host_received_ns"] / 1e9
        if group and now <= group[-1][1].vision.captured_s:
            raise ValueError(f"Non-increasing capture time at {fid}")
        image = cv2.imdecode(np.frombuffer((root/row["image"]).read_bytes(), np.uint8),
                             cv2.IMREAD_COLOR_RGB)
        if image is None or image.shape != (652, 368, 3):
            raise ValueError(row["image"])
        # No recorded cards, HP, meter, vision or policy outputs enter the readers.
        old = row["state"]
        timer = SimpleNamespace(time_left=old["time_left"] if old["time_left"] is not None
                                else float("inf"), overtime=old["overtime"])
        s = SimpleNamespace(timer=timer, allies=[], enemies=[])
        s.cards, s.ready = cards.run(image)
        s.towers = tower.run(image)
        number, = meter._model.read([crop(image, ELIXIR_NUMBER_BOX)])
        ocr = number is not None and 0 <= number <= 10
        s.elixir = number if ocr else elixir_from_bar(image)
        s.vision = vision.snapshot(s, image, now, cards.evidence, tower.evidence, ocr)
        group.append((row, s))
    if not games:
        raise ValueError("No battle frames")
    return games.values()


def audit_identity(group, j, slot):
    """Retrospective only. Allow the art to settle before the slot goes blank."""
    start = group[j][1].vision.captured_s
    best = None
    for row, state in group[j:]:
        card = state.vision.cards[slot+1]
        if not card.base_id or state.vision.captured_s - start > .30:
            break
        if best is None or card.confidence > best.confidence:
            best = card
        if row is not group[j][0] and (row.get("action") or {}).get("kind") == "play":
            break
    return best.base_id if best and best.confidence >= .55 else None


def measure(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    reference = manifest["session_id"] == REFERENCE
    counts = Counter()
    blocked, missed, hp, opening = [], [], {}, []
    jumps = {"recorded": [], "m4": []}
    meter_errors = {"recorded": [], "m4": []}
    latency = {"recorded": [], "m4": []}
    taps, princess_misses = [], []
    votes = Counter()
    sources = Counter()
    seen_hp, seen_princess, seen_meter = set(), set(), set()
    for group in read_states(root, manifest):
        first = next((r["frame_id"] for r,s in group if s.vision.hand_stable), None)
        opening.append(first)
        last_tap = -float("inf")
        for j, (row, s) in enumerate(group):
            counts["frames"] += 1
            old, v, fid = row["state"], s.vision, row["frame_id"]
            if reference and fid in HP:
                hp[fid] = [HP[fid], old["towers"]["ally_king"]["hp"], v.towers["ally_king"].hp]
                seen_hp.add(fid)
                for label, value in zip(("recorded", "m4"), hp[fid][1:]):
                    counts[label+"_king_correct"] += int(value == HP[fid])
            if reference and fid in PRINCESS_HP:
                seen_princess.add(fid)
                for name, target in zip(PRINCESSES, PRINCESS_HP[fid], strict=True):
                    for label, value in (("recorded", old["towers"][name]["hp"]),
                                         ("m4", v.towers[name].hp)):
                        counts[label+"_princess_correct"] += int(value == target)
                        if value != target:
                            princess_misses.append([fid, name, label, target, value])
            if reference and fid in METER:
                seen_meter.add(fid)
                meter_errors["recorded"].append(abs(old["elixir"] - METER[fid]))
                meter_errors["m4"].append(abs(v.elixir - METER[fid]))
            sources[v.elixir_source] += 1
            action = row.get("action") or {}
            tapped = action.get("kind") == "play"
            if tapped:
                last_tap = v.captured_s
            # Stability is one-frame retention of eligible slots, excluding a
            # selected slot. Report coverage too: rejecting everything cannot pass.
            if j+1 < len(group):
                nxt, ns = group[j+1]
                for label, slots, hand, following in (
                    ("recorded", old["ready"], old["hand"], nxt["state"]["hand"]),
                    ("m4", s.ready, [c.base_id for c in v.cards[1:]],
                     [c.base_id for c in ns.vision.cards[1:]])):
                    for k in slots:
                        if tapped and k == action["hand_index"]:
                            continue
                        counts[label+"_eligible"] += 1
                        counts[label+"_stable"] += int(hand[k] == following[k])
                # Exclude 1 second after every submission and capture gaps.
                if ns.vision.captured_s-v.captured_s <= .30 and v.captured_s-last_tap > 1:
                    jumps["recorded"].append(abs(nxt["state"]["elixir"]-old["elixir"]))
                    jumps["m4"].append(abs(ns.vision.elixir-v.elixir))
            if not tapped:
                continue
            counts["submitted"] += 1
            slot = action["hand_index"]
            truth = TRUTH[fid] if reference else None
            audit = audit_identity(group, j, slot)
            tap = dict(frame=fid, expected=truth, recorded=action["card"], audit=audit,
                       candidate=v.cards[slot+1].base_id, form=v.cards[slot+1].form,
                       confidence=v.cards[slot+1].confidence)
            taps.append(tap)
            if reference:
                counts["audit_correct"] += int(audit == truth)
                counts["m4_open_errors"] += 0
            upcoming = group[j+1:]
            for r, later in upcoming:
                event = r.get("play_event") or {}
                if event.get("kind") == "confirmed":
                    counts["recorded_confirmed"] += 1
                    latency["recorded"].append(round(1000*(later.vision.captured_s-v.captured_s), 2))
                    if reference:
                        counts["recorded_correct"] += int(event["card"] == truth)
                        if j < 15:
                            counts["recorded_open_errors"] += int(event["card"] != truth)
                    break
                if event or (r.get("action") or {}).get("kind") == "play":
                    break
            if slot not in s.ready or not v.hand_stable or s.cards[slot+1].cost > s.elixir:
                blocked.append(fid)
                tap["result"] = ("deal" if not v.hand_stable else
                                 "slot" if slot not in s.ready else "cost")
                continue
            card = s.cards[slot+1]
            if reference and j < 15:
                counts["m4_open_errors"] += int(card.name != truth)
            proof = PendingPlay.begin(s, Play(slot, action["tile_x"], action["tile_y"]),
                                      v.captured_s, 2.5)
            tap["result"] = "inconclusive"
            for offset, (r, future) in enumerate(upcoming, 1):
                at = future.vision.captured_s
                if at > proof.deadline or r["frame_id"] != fid + offset:
                    break
                if proof.landed(future, at):
                    counts["m4_confirmed"] += 1
                    votes[proof.evidence] += 1
                    tap.update(result=proof.evidence, spend=proof.spend, confirmed_frame=r["frame_id"])
                    latency["m4"].append(round(1000*(at-v.captured_s), 2))
                    if reference:
                        counts["m4_correct"] += int(card.name == truth)
                    break
                if (r.get("action") or {}).get("kind") == "play":
                    break
            if tap["result"] == "inconclusive":
                tap["reason"] = proof.evidence
                missed.append(fid)
    if reference and ({t["frame"] for t in taps} != TRUTH.keys() or seen_hp != HP.keys()
                      or seen_princess != PRINCESS_HP.keys() or seen_meter != METER.keys()):
        raise ValueError("Reference annotations do not match recording")
    return dict(session=manifest["session_id"], reviewed=reference, counts=dict(counts),
                opening_unlocked=opening, blocked=blocked, inconclusive=missed,
                evidence=dict(votes), taps=taps, princess_misses=princess_misses,
                confirmation_capture_delta_ms={k: percentile(v) for k,v in latency.items()},
                elixir_sources=dict(sources),
                elixir_approx_mae={k: round(float(np.mean(v)), 3) for k,v in meter_errors.items() if v},
                hp_expected_old_new=hp,
                elixir_abs_delta={k: dict(n=len(v), p95=round(float(np.percentile(v,95)),3),
                                         jumps_over_half=sum(x>.5 for x in v))
                                  for k,v in jumps.items() if v})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("runs")/REFERENCE)
    parser.add_argument("--out", type=Path, help="Save the full report with per-tap evidence")
    args = parser.parse_args()
    report = measure(args.root)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        del report["taps"]
    print(json.dumps(report, indent=2, allow_nan=False))
