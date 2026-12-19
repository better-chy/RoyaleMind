"""Pair actual recordings independently of shadow vision, including battle exits."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from clashroyalebuildabot.bot.plays import Play


@dataclass(frozen=True)
class HistoricalPlay:
    card: str
    status: str
    play: Play


def battle_exit(row):
    # Recorder encodes state=None as "error". Runner retains pending plays there.
    return row["state"]["screen"] not in ("in_game", "error")


def ledger(rows):
    """Consume the previous terminal before accepting a play on the same frame."""
    pending = None
    receipts, history = {}, []
    for i, row in enumerate(rows):
        fid, pts = row["frame_id"], row["device_capture_s"]
        if i and (pts <= rows[i-1]["device_capture_s"] or fid <= rows[i-1]["frame_id"]):
            raise ValueError("Non-increasing PTS or frame ID")
        battle = row["state"]["screen"] == "in_game"
        event = row.get("play_event")
        action = row.get("action") or {}
        if row["state"]["screen"] == "error":
            if event or action.get("kind") == "play":
                raise ValueError(f"Unpaired action or terminal on read error at {fid}")
            continue
        if event:
            status = event["kind"]
            if (not pending or event["card"] != pending[2]["card"]
                    or status not in ("confirmed", "timeout", "unresolved")
                    or (not battle and status != "unresolved")):
                raise ValueError(f"Unpaired historical receipt at {fid}")
            start, at, previous = pending
            play = Play(previous["hand_index"], previous["tile_x"], previous["tile_y"])
            receipt = receipts[fid] = HistoricalPlay(event["card"], status, play)
            history.append(dict(start=start, start_pts=at, fid=fid, pts=pts,
                                evidence=event.get("evidence"), **asdict(receipt)))
            pending = None
        if not battle and pending:
            raise ValueError(f"Missing terminal on battle exit at {fid}")
        if action.get("kind") == "play":
            if pending or not battle:
                raise ValueError(f"Invalid or overlapping play at {fid}")
            pending = fid, pts, action
    if pending:
        raise ValueError(f"Missing terminal for play at {pending[0]}")
    return receipts, history


def audit_summary(history, baseline, candidate):
    starts = {r["start"] for r in history}
    if len(starts) != len(history) or starts != baseline.keys() or starts != candidate.keys():
        raise ValueError("Unpaired audited play")
    return dict(history=history, recorded=Counter(r["status"] for r in history),
                changed_receipt=sum(baseline[k] != candidate[k] for k in starts),
                new_timeouts=sum(candidate[k][0] == "timeout" and baseline[k][0] != "timeout"
                                 for k in starts))


def correct_archive(root, summary):
    """Correct only the sealed round-two battle-gap audit. No inference or labels."""
    data = summary.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != "61c9e7aeab3c8df43740eb411ab8e694ae44238e8af396e96038d3c33dbaee07":
        raise ValueError("Expected original round-two summary")
    archive = json.loads(data)["brains"]
    result = dict(summary_sha256=sha, games={})
    for game in archive["general"]:
        if game == "all":
            continue
        raw = (root / game / "events.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        _, history = ledger(rows)
        exits = [r["frame_id"] for r in rows if battle_exit(r)]
        entry = result["games"][game] = dict(events_sha256=hashlib.sha256(raw).hexdigest(),
                                             frames=len(rows), brains={})
        for brain, reports in archive.items():
            old = reports[game]
            combat = [{k: r[k] for k in ("fid", "pts", "card", "status", "play")}
                      for r in history if r["fid"] not in exits]
            if combat != old["history"]:
                raise ValueError("Recorded combat history changed")
            audits, changes = {}, []
            for mode in ("m53", "candidate"):
                audit = audits[mode] = {}
                for key, proxy in old[mode]["audit"].items():
                    start = int(key)
                    gap = next((fid for fid in exits if start < fid < proxy[1]), None)
                    audit[start] = proxy
                    if gap is not None:
                        audit[start] = ["unresolved", gap, None]
                        changes.append(dict(mode=mode, start=start, old_proxy=proxy,
                                            corrected=audit[start]))
            report = audit_summary(history, audits["m53"], audits["candidate"])
            report.update(audits=audits, changes=changes,
                          counts={k: Counter(v[0] for v in a.values()) for k, a in audits.items()})
            entry["brains"][brain] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = correct_archive(args.runs, args.summary)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
