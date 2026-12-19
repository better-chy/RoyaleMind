"""Score sealed predictions after replay. No model code reads independent labels."""

import argparse
from collections import Counter
import hashlib
import json
from math import fsum, sqrt
from pathlib import Path

from .m6_eval import match
from .m6_owner import SMALL
from .m6_protocol import independent_decks
from .m6_sample import read


def wilson(k, n):
    if not n:
        return None
    z = 1.96
    p = k / n
    mid = p + z*z/(2*n)
    pad = z * sqrt((p*(1-p) + z*z/(4*n))/n)
    return [round((mid + sign*pad)/(1+z*z/n), 5) for sign in (-1, 1)]


def rate(k, n):
    return dict(correct=k, n=n, rate=k/n if n else None, wilson95=wilson(k, n))


def owner_map(units, event):
    """A label refers to recorded order. Never assume replay ordinals survived."""
    actual = [(u["enemy"], u["name"], u["x"], u["y"]) for u in units]
    original = [(bool(side), u["name"], u["tile_x"], u["tile_y"])
                for side, key in enumerate(("allies", "enemies")) for u in event[key]]
    return [original.index(key) if actual.count(key) == original.count(key) == 1 else None
            for key in actual]


def add_frame(counts, errors, truth, predictions, units, indices, drops):
    # Position/team matching precedes the independent identity check. No matching
    # bonus for knowing the owner, the unit name or the target HP.
    links = match(truth, predictions)
    counts["frames"] += 1
    counts["direct"] += len(predictions)
    counts["unmatched_direct"] += len(predictions) - len(links)
    counts["cache_outputs"] += sum(u["hp_source"] == "cache" for u in units)
    for i, bar in enumerate(truth):
        core = bar.get("name") not in SMALL
        counts["core"] += core
        counts["truth"] += 1
        owner = bar["owner"]
        pred = predictions[links[i]] if i in links else None
        if pred:
            counts["located_team"] += 1
        if owner is None:
            counts["unknown_owner"] += 1
            counts["unknown_core"] += core
            counts["direct_unknown_owner"] += int(pred is not None)
            continue
        if owner in indices:
            cached = units[indices.index(owner)]
            if cached["hp_source"] == "cache" and bar["hp"] is not None:
                errors["cache"].append(abs(cached["hp_ratio"] - bar["hp"]))
        if not pred:
            continue
        j = pred["unit"]
        if indices[j] is None:
            counts["unmapped_replay"] += 1
        elif indices[j] != owner:
            counts["wrong_owner"] += 1
        elif bar.get("name") and units[j]["name"] != bar["name"]:
            counts["wrong_name"] += 1
        elif pred.get("hp") is not None:
            counts["correct"] += 1
            counts["correct_core"] += core
            if bar["hp"] is not None:
                error = abs(pred["hp"] - bar["hp"])
                errors["direct"].append(error)
                if i in drops:
                    errors["hp_drop_proxy"].append(error)


def summarize(counts, errors):
    coverage = rate(counts["correct_core"], counts["core"])
    accuracy = rate(counts["correct"], counts["direct"])
    means = {k: fsum(v) / len(v) if v else None for k, v in errors.items()}
    mae = {k: dict(n=len(errors[k]), pp=round(100*v, 4) if v is not None else None)
           for k, v in means.items()}
    return dict(counts=dict(counts), coverage=coverage, accuracy=accuracy,
                known_coverage=rate(counts["correct_core"], counts["core"]-counts["unknown_core"]),
                known_accuracy=rate(counts["correct"], counts["direct"]-counts["direct_unknown_owner"]),
                mae=mae, enough=counts["frames"] >= 200 and counts["core"] >= 200,
                point_targets=bool((coverage["rate"] or 0) >= .95 and (accuracy["rate"] or 0) >= .99
                                   and means["direct"] is not None and means["direct"] <= .05))


def evaluate(samples, labels, predicted):
    keys = [(s["game"], s["frame_id"]) for s in samples]
    expected = list(range(len(samples)))
    by_id = {r["id"]: r["bars"] for r in labels}
    if (not samples or len(set(keys)) != len(keys) or [s["id"] for s in samples] != expected
            or len(labels) != len(expected) or sorted(by_id) != expected):
        raise ValueError("Invalid sealed manifest or labels")
    if set(keys) != set(predicted):
        raise ValueError("Incomplete or unpaired evaluation")
    result = {}
    for game in sorted({k[0] for k in keys}) + ["all"]:
        selected = sorted((k, by_id[i]) for i, k in enumerate(keys) if game in ("all", k[0]))
        result[game] = {}
        for mode in ("m53", "legacy", "candidate"):
            counts = Counter()
            errors = {k: [] for k in ("direct", "cache", "hp_drop_proxy")}
            previous = {}
            for (g, fid), truth in selected:
                row = predicted[g, fid]
                ev = row["recorded"]
                raw = ev["allies"] + ev["enemies"]
                tracks = ev.get("vision", {}).get("units", [])
                if len(tracks) != len(raw):
                    tracks = []
                branch = row["m53" if mode == "m53" else "candidate"]
                units = branch["units"]
                indices = owner_map(units, ev)
                preds = branch["legacy" if mode == "legacy" else "direct"]
                drops = set()
                owners = set()
                for i, bar in enumerate(truth):
                    o = bar["owner"]
                    if o is None:
                        continue
                    if (type(o) is not int or not 0 <= o < len(raw) or o in owners
                            or (o >= len(ev["allies"])) != bar["enemy"]):
                        raise ValueError(f"Invalid owner {g}/{fid}/{o}")
                    owners.add(o)
                    if not tracks or bar["hp"] is None or tracks[o]["entity_id"] is None:
                        continue
                    key = (g, tracks[o]["entity_id"], bar["enemy"], raw[o]["name"])
                    if key in previous:
                        last, pts, hp = previous[key]
                        if fid == last+1 and 0 < row["pts"]-pts <= .35 and hp > bar["hp"]:
                            drops.add(i)
                    previous[key] = fid, row["pts"], bar["hp"]
                # The old single-frame M6 matcher has no cache of its own.
                if mode == "legacy":
                    units = [dict(u, hp_source="unknown") for u in units]
                counts["drop_proxy_truth"] += len(drops)
                counts["missed_state"] += int(not branch["seen"])
                add_frame(counts, errors, truth, preds, units, indices, drops)
            result[game][mode] = summarize(counts, errors)
    return result


def verify_sources(handoff, samples, predicted):
    """Audit recorded PTS and original frame identity before joining labels."""
    root = handoff.parent.parent
    for game in {s["game"] for s in samples}:
        if Path(game).name != game or not game.startswith("20"):
            raise ValueError("Invalid recording directory")
        events = read(root / game / "events.jsonl")
        by_id = {e["frame_id"]: e for e in events}
        if len(events) != len(by_id):
            raise ValueError("Duplicate event")
        for s in samples:
            if s["game"] != game:
                continue
            fid = s["frame_id"]
            row = predicted[game, fid]
            event = by_id[fid]
            if (s["sha256"] != event["native_sha256"]
                    or row["pts"] != event["device_capture_s"]
                    or any(row["recorded"][k] != event["state"][k] for k in ("allies", "enemies"))):
                raise ValueError(f"Changed event {game}/{fid}")
            for mode in ("m53", "candidate"):
                branch = row[mode]
                sources = {i for i, u in enumerate(branch["units"]) if u["hp_source"] == "rgb"}
                if (len(branch["direct"]) != len(sources)
                        or {d["unit"] for d in branch["direct"]} != sources):
                    raise ValueError("Direct outputs differ from policy input")


def assess(directory, handoff):
    data = (directory / "predictions.jsonl").read_bytes()
    meta = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    sample = (handoff / "sample.jsonl").read_bytes()
    if (hashlib.sha256(sample).hexdigest() != meta["sample_sha256"]
            or hashlib.sha256(data).hexdigest() != meta["predictions_sha256"]):
        raise ValueError("Manifest or predictions changed")
    samples = [json.loads(s) for s in sample.splitlines() if s.strip()]
    deck_count = independent_decks(handoff.parent.parent, samples, meta)
    rows = [json.loads(line) for line in data.splitlines()]
    if any(r.get("candidate_id") != meta["candidate_id"] for r in rows):
        raise ValueError("Predictions do not match the frozen candidate")
    predicted = {(r["game"], r["frame_id"]): r for r in rows}
    if len(rows) != len(predicted):
        raise ValueError("Duplicate predictions")
    verify_sources(handoff, samples, predicted)
    labels = (handoff / "labels.jsonl").read_bytes()
    scores = evaluate(samples, [json.loads(s) for s in labels.splitlines() if s.strip()], predicted)
    scores["labels_sha256"] = hashlib.sha256(labels).hexdigest()
    scores["candidate_id"] = meta["candidate_id"]
    scores["distinct_decks"] = deck_count
    scores["sample_sha256"] = meta["sample_sha256"]
    scores["predictions_sha256"] = meta["predictions_sha256"]
    with (directory / "scores.json").open("x", encoding="utf8") as f:
        json.dump(scores, f, indent=2, allow_nan=False)
    print(json.dumps(scores["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("handoff", type=Path)
    args = parser.parse_args()
    assess(args.directory, args.handoff)
