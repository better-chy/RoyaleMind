"""Strict, device-free replay of two independent readers and FirstLight sessions."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass
import hashlib
import json
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from clashroyalebuildabot import Cards, ScreenName
from clashroyalebuildabot.bot.plays import Play
from loguru import logger

from .bars import unit_health
from .confirmation import PendingPlay
from .evaluation import percentile
from .firstlight_adapter import Bridge, DecisionClock, FirstLightPolicy, encode
from .m6_compare import attach, read_crop
from .m6_data import TRAIN, VAL, native_box
from .m6_owner import THRESHOLD, assign, readings
from .m6_sample import DEV, OUT, native_rgb, read
from .m6_tracks import consistency, pair_tracks
from .m6_worker import SHAPE
from .policies import Observation, Receipt, Session
from .scrcpy import downscale_rgb
from .state_adapter import CalibratedStateReader
from .worker import Worker

MODES = ("m53", "candidate")
BRAINS = ("general", "active_il")


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class HistoricalPlay:
    card: str
    status: str
    play: Play


class Audit:
    """Re-evaluate real recorded plays, never credit a shadow proposal with a tap."""

    def __init__(self):
        self.pending = None
        self.status = {}

    def step(self, state, fid, pts, action):
        if self.pending:
            start, proof = self.pending
            if proof.landed(state, pts):
                self.status[start] = ("confirmed", fid, proof.evidence)
                self.pending = None
            elif pts >= proof.deadline or action:
                self.status[start] = ("timeout" if pts >= proof.deadline else "unresolved", fid, proof.evidence)
                self.pending = None
        if action:
            slot = action["hand_index"]
            card = state.cards[slot + 1] if len(state.cards) == 5 else None
            if not card or card.name != action["card"]:
                self.status[fid] = ("slot_mismatch", fid, None)
                return
            play = Play(slot, action["tile_x"], action["tile_y"])
            self.pending = fid, PendingPlay.begin(state, play, pts, 2.5)
            self.status[fid] = ("unresolved", fid, None)


class Branch:
    def __init__(self, stack, game, deck, brain, bridge, infer):
        self.reader = stack.enter_context(closing(CalibratedStateReader(
            [Cards.by_name(c) for c in deck], replay=True)))
        self.infer = infer
        self.audit = Audit()
        self.clock = DecisionClock()
        self.history = []
        policy = FirstLightPolicy(deck, brain, bridge=bridge, read_only=True, sample=False)
        self.session = Session(policy)
        self.session.start(game)
        stack.callback(self.session.end, "recording_end")

    def measure(self, ref, state, *, previous, anchors):
        if not self.infer:
            return unit_health(ref, state, previous=previous, anchors=anchors, direct=self.direct)
        self.boxes = self.future.result()["detections"]
        tracker = self.reader.unit_tracker
        by_id = {t.id: (t.x, t.y) for t in tracker.tracks}
        positions = [by_id[k] for k in pair_tracks(state, tracker)]
        self.direct = assign(readings(self.rgb, self.boxes), state, positions)
        return {d["unit"]: (d["hp"], round(.9 - d["cost"] / 160, 3)) for d in self.direct}

    def step(self, rgb, fid, pts, receipt, action, sampled):
        self.direct = []
        self.reader.vision.entities.measure = self.measure
        start = perf_counter_ns()
        if self.infer:
            self.rgb = rgb
            self.future = self.infer(rgb)
        state = self.reader.read_at(downscale_rgb(rgb), pts)
        ready = perf_counter_ns()
        if receipt and receipt.status == "confirmed":
            self.reader.record_play(Cards.by_name(receipt.card), receipt.play.tile_x,
                                    receipt.play.tile_y, pts)
        timing = dict(seen=False, fid=fid, pts=pts, state_ms=(ready-start)/1e6, action_ms=None,
                      tick=None, proposal=None, inputs=None, other=None)
        if state is None or state.screen != ScreenName.IN_GAME:
            if self.infer:
                self.future.result()
            self.history.append(dict(pts=pts, units=[]))
            return timing, dict(seen=False, units=[], direct=[], legacy=[])
        timing["seen"] = True
        tick = self.clock.sample(state.vision)
        decide = tick is not None and tick >= 90 and state.vision.hand_stable
        obs = Observation(fid, state, pts, allow_play=decide)
        observed = Receipt(fid, receipt.play, receipt.status) if receipt else None
        item = self.session.step(obs, observed, decide=decide)
        end = perf_counter_ns()
        if decide:
            if not item or item.get("tick") != tick:
                raise ValueError("FirstLight clock mismatch")
            timing.update(action_ms=(end-start)/1e6, proposal=item)
        if tick is not None:
            packet = encode(obs)
            timing.update(tick=tick, inputs=fingerprint(packet))
            for u in packet["game"]["units"]:
                for field in ("hp_source", "hp_confidence", "hp_ratio", "hp_age_ms"):
                    u.pop(field)
            timing["other"] = fingerprint(packet)
        self.audit.step(state, fid, pts, action)
        ids = pair_tracks(state, self.reader.unit_tracker)
        units = [dict(asdict(u), track=key, local=u.entity_id)
                 for u, key in zip(state.vision.units, ids, strict=True)]
        self.history.append(dict(pts=pts, units=units))
        if not sampled:
            return timing, None
        legacy = []
        if self.infer:
            legacy = attach([v for d in self.boxes if d["cls"] == 0 and d["conf"] >= THRESHOLD
                             and (v := read_crop(rgb, d["box"])) is not None], state)
        else:
            self.direct = [dict(d, box=native_box(d["box"])) for d in self.direct]
        return timing, dict(seen=True, units=units, direct=self.direct, legacy=legacy)


def choice(item):
    return tuple(item.get(k) for k in ("kind", "card", "hand_index", "tile_x", "tile_y"))


def stats(pairs):
    result = {}
    for mode in MODES:
        rows = [pair[mode] for pair in pairs]
        decisions = [r for r in rows if r["proposal"]]
        result[mode] = dict(frames=len(rows), scored=len(decisions),
                            actions=Counter(r["proposal"]["kind"] for r in decisions),
                            state_ms=percentile([r["state_ms"] for r in rows]),
                            action_ms=percentile([r["action_ms"] for r in decisions]),
                            over350=sum(r["action_ms"] > 350 for r in decisions))
    both = [(p["m53"], p["candidate"]) for p in pairs]
    if any((a["fid"], a["pts"], a["tick"], bool(a["proposal"])) !=
           (b["fid"], b["pts"], b["tick"], bool(b["proposal"])) for a, b in both):
        raise ValueError("Unpaired decisions")
    result["ticks"] = sum(a["tick"] is not None for a, b in both)
    result["changed_input"] = sum(a["inputs"] != b["inputs"] for a, b in both)
    result["changed_non_hp"] = sum(a["other"] != b["other"] for a, b in both)
    result["changed_action"] = sum(choice(a["proposal"]) != choice(b["proposal"])
                                   for a, b in both if a["proposal"])
    result["new_over350"] = sum(a["action_ms"] <= 350 < b["action_ms"]
                                for a, b in both if a["proposal"])
    for field in ("state_ms", "action_ms"):
        if result["m53"][field]:
            result[field + "_p95_ratio"] = result["candidate"][field]["p95"] / result["m53"][field]["p95"]
    return result


def replay(root, game, selected, brain, bridges, infer, log, limit=None):
    deck = json.loads((root / game / "manifest.json").read_text(encoding="utf8"))["configured_deck"]
    rows = [r for r in read(root / game / "events.jsonl") if r["state"]["screen"] == "in_game"]
    pending = None
    pairs, predictions, receipts = [], [], []
    with ExitStack() as stack:
        branches = {k: Branch(stack, game, deck, brain, bridges[k], infer if k == "candidate" else None)
                    for k in MODES}
        for i, row in enumerate(rows[:limit]):
            fid, pts = row["frame_id"], row["device_capture_s"]
            if i and (pts <= rows[i-1]["device_capture_s"] or fid <= rows[i-1]["frame_id"]):
                raise ValueError("Non-increasing PTS or frame ID")
            rgb = native_rgb(root, game, row)
            event, action = row.get("play_event"), row.get("action")
            receipt = None
            if event:
                if not pending or event["card"] != pending["card"]:
                    raise ValueError(f"Unpaired historical receipt at {game}/{fid}")
                receipt = HistoricalPlay(event["card"], event["kind"],
                    Play(pending["hand_index"], pending["tile_x"], pending["tile_y"]))
                receipts.append(dict(fid=fid, pts=pts, **asdict(receipt)))
                pending = None
            if (action or {}).get("kind") == "play":
                pending = action
            else:
                action = None
            times, pred = {}, {}
            for mode in MODES if i % 2 == 0 else reversed(MODES):
                times[mode], pred[mode] = branches[mode].step(rgb, fid, pts, receipt, action, fid in selected)
            pairs.append(times)
            log.write(json.dumps(dict(game=game, brain=brain, **times), allow_nan=False) + "\n")
            if fid in selected:
                recorded = {k: row["state"][k] for k in ("allies", "enemies")}
                recorded["vision"] = {"units": row["state"].get("vision", {}).get("units", [])}
                predictions.append(dict(game=game, frame_id=fid, pts=pts, recorded=recorded, **pred))
            if i % 200 == 0:
                print(brain, game, i, len(rows), flush=True)
        report = stats(pairs)
        report.update(deck=deck, history=receipts, recorded=Counter(r["status"] for r in receipts))
        for k, b in branches.items():
            report[k]["tracking"] = consistency(b.history)
            report[k]["audit"] = b.audit.status
            report[k]["missing_state"] = sum(not p[k]["seen"] for p in pairs)
        a, b = [v.audit.status for v in branches.values()]
        report["changed_receipt"] = sum(a.get(k) != b.get(k) for k in a.keys() | b.keys())
        report["new_timeouts"] = sum(v[0] == "timeout" and a.get(k, (None,))[0] != "timeout"
                                     for k, v in b.items())
        return report, predictions, pairs


def run(directory, handoff, python, *, dev_limit=None):
    root = handoff.parent.parent
    data = (handoff / "sample.jsonl").read_bytes()
    samples = [json.loads(line) for line in data.splitlines() if line.strip()]
    selected = {}
    for i, s in enumerate(samples):
        game = s["game"]
        if (Path(game).name != game or not game.startswith("20") or s["id"] != i
                or s["frame_id"] in selected.setdefault(game, set())):
            raise ValueError("Invalid sample")
        old = game.split("-")[-1] in (*DEV, *TRAIN, *VAL)
        if old != (dev_limit is not None):
            raise ValueError("Development and evaluation games must remain separate")
        selected[game].add(s["frame_id"])
    if not selected:
        raise ValueError("No games")
    directory.mkdir(parents=True, exist_ok=False)
    summary = dict(sample_sha256=hashlib.sha256(data).hexdigest(), input_enabled=False,
                   dev_limit=dev_limit, brains={})
    with ExitStack() as stack:
        memory = SharedMemory(create=True, size=int(np.prod(SHAPE)))
        stack.callback(memory.unlink)
        stack.callback(memory.close)
        slot = np.ndarray(SHAPE, dtype=np.uint8, buffer=memory.buf)
        slot.fill(0)
        worker = stack.enter_context(closing(Worker(
            [str(python), "-B", "-u", "-m", "royale.m6_worker", memory.name],
            OUT.parents[1], "M6", timeout=10)))
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        summary.update(worker.info)

        def infer(rgb):
            np.copyto(slot, rgb)
            return pool.submit(worker.call, "detect")

        log = stack.enter_context((directory / "pairs.jsonl").open("x", encoding="utf8"))
        baseline = None
        streams = {}
        for brain in BRAINS:
            reports = summary["brains"][brain] = {}
            combined, predictions = [], []
            with ExitStack() as workers:
                bridges = {k: workers.enter_context(closing(Bridge(brain))) for k in MODES}
                for game, ids in selected.items():
                    result, rows, pairs = replay(root, game, ids, brain, bridges, infer, log, dev_limit)
                    reports[game] = result
                    signature = fingerprint([
                        [(p[k]["fid"], p[k]["pts"], p[k]["inputs"]) for k in MODES]
                        for p in pairs
                    ] + [result["history"]])
                    if streams.setdefault(game, signature) != signature:
                        raise ValueError("FirstLight observations or receipts diverged between brains")
                    result["input_sha256"] = signature
                    predictions.extend(rows)
                    combined.extend(pairs)
                    print(brain, game, "done", len(rows), flush=True)
            reports["all"] = stats(combined)
            if baseline is None:
                baseline = predictions
            elif predictions != baseline:
                raise ValueError("Different state inputs across brains")
        if dev_limit is None and len(baseline) != len(samples):
            raise ValueError("Missing held-out frames")
        payload = b"".join((json.dumps(row, allow_nan=False) + "\n").encode() for row in baseline)
        (directory / "predictions.jsonl").write_bytes(payload)
        summary["predictions_sha256"] = hashlib.sha256(payload).hexdigest()
        (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    logger.remove()
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("handoff", type=Path)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--dev-limit", type=int, help="Historical development games only")
    args = parser.parse_args()
    run(args.directory, args.handoff, args.vision, dev_limit=args.dev_limit)
