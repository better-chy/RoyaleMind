"""Formal scoring must reject historical inputs even with matching file digests."""

import hashlib
import json

import pytest

from royale.m6_assess import assess
from royale.m6_protocol import BRAINS, ENGINE_SHA, candidate_id
from royale.m6_sample import write

DECK = ["hog_rider", "musketeer", "cannon", "fireball", "the_log", "ice_golem", "ice_spirit", "skeletons"]


def archive(root, *, suffix="aaaaaaaa", decks=None, error=None):
    handoff, output = root / "m6" / "blind", root / "results"
    decks = decks or [DECK, ["knight", *DECK[1:]], ["goblin_barrel", *DECK[1:]]]
    identity = candidate_id()
    meta = dict(candidate_id=identity, dev_limit=None, input_enabled=False, engine=ENGINE_SHA,
                brains={b: {} for b in BRAINS})
    samples, labels, predictions = [], [], []
    recorded = dict(allies=[dict(name="knight", tile_x=1, tile_y=3)], enemies=[])
    bar = dict(box=[5, 80, 40, 90], enemy=False, hp=.25)
    unit = dict(name="knight", x=1, y=3, enemy=False, hp_source="rgb", hp_ratio=.25)
    branch = dict(seen=True, units=[unit], direct=[dict(bar, unit=0)], legacy=[])
    for i, deck in enumerate(decks):
        game = "20261219T123456Z-" + (suffix if not i else f"{i:08x}")
        for b in BRAINS:
            meta["brains"][b][game] = dict(deck=deck)
        events = []
        for fid in range(1, 1 + len(range(i, 200, len(decks)))):
            idx = len(samples)
            samples.append(dict(id=idx, game=game, frame_id=fid, sha256=str(idx)))
            events.append(dict(frame_id=fid, native_sha256=str(idx), device_capture_s=fid,
                               state=dict(recorded, screen="in_game")))
            predictions.append(dict(game=game, frame_id=fid, pts=fid, recorded=recorded,
                                    candidate_id=identity, m53=branch, candidate=branch))
            labels.append(dict(id=idx, bars=[dict(bar, owner=0, name="knight")]))
        write(root / game / "events.jsonl", events)
        (root / game / "manifest.json").write_text(json.dumps(dict(session_id=game, configured_deck=deck)))
    if error == "prefix":
        meta["dev_limit"] = 200
    elif error == "legacy":
        meta.pop("candidate_id")
    elif error == "owner":
        meta["candidate_id"] = dict(identity, owner_sha256="old")
    elif error == "engine":
        meta["engine"] = "other"
    elif error == "old_row":
        predictions[-1].pop("candidate_id")
    elif error == "deck":
        meta["brains"]["active_il"][game]["deck"] = DECK
    write(handoff / "sample.jsonl", samples)
    write(handoff / "labels.jsonl", labels)
    write(output / "predictions.jsonl", predictions)
    meta["sample_sha256"] = hashlib.sha256((handoff / "sample.jsonl").read_bytes()).hexdigest()
    meta["predictions_sha256"] = hashlib.sha256((output / "predictions.jsonl").read_bytes()).hexdigest()
    (output / "summary.json").write_text(json.dumps(meta))
    return output, handoff


@pytest.mark.parametrize("suffix", ["4ba0fda6", "e6fb1736", "b38eafa5", "bec209df", "db306a84"])
def test_assessment_rejects_nonindependent_games(tmp_path, suffix):
    output, handoff = archive(tmp_path, suffix=suffix)
    with pytest.raises(ValueError, match="separate|sealed"):
        assess(output, handoff)
    assert not (output / "scores.json").exists()


@pytest.mark.parametrize("error", ["prefix", "legacy", "owner", "engine", "old_row", "deck"])
def test_assessment_rejects_unbound_archive(tmp_path, error):
    output, handoff = archive(tmp_path, error=error)
    with pytest.raises(ValueError, match="full no-click|candidate|deck mismatch"):
        assess(output, handoff)
    assert not (output / "scores.json").exists()


@pytest.mark.parametrize("decks", [[DECK], [DECK, DECK[::-1], DECK[1:] + DECK[:1]]])
def test_one_deck_cannot_pass_by_reordering_or_repeating_games(tmp_path, decks):
    output, handoff = archive(tmp_path, decks=decks)
    with pytest.raises(ValueError, match="three distinct"):
        assess(output, handoff)


def test_candidate_rejects_drift_even_with_same_engine(tmp_path, monkeypatch):
    from royale import m6_owner

    altered = tmp_path / "owner.py"
    altered.write_text("THRESHOLD = 0.1")
    monkeypatch.setattr(m6_owner, "__file__", str(altered))
    with pytest.raises(ValueError, match="R3 freeze"):
        candidate_id()


def test_full_independent_archive(tmp_path):
    output, handoff = archive(tmp_path)
    assess(output, handoff)
    scores = json.loads((output / "scores.json").read_text())
    assert scores["distinct_decks"] == 3 and scores["candidate_id"] == candidate_id()
    candidate = scores["all"]["candidate"]
    assert candidate["enough"] and candidate["point_targets"]
    assert candidate["counts"]["frames"] == candidate["counts"]["core"] == 200
