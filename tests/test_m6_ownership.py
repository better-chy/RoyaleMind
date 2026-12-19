from collections import Counter
from types import SimpleNamespace

import pytest

from royale.m6_assess import add_frame, owner_map, summarize
from royale.m6_owner import assign, distance
from royale.layout import MUMU_FULLSCREEN


def test_direct_requires_identity_and_known_owner():
    bars = [dict(box=[i*50, 80, i*50+36, 90], enemy=True, hp=.4, owner=o)
            for i, o in enumerate([1, None, 2, 3])]
    preds = [dict(box=b["box"], enemy=True, unit=j, hp=.43)
             for b, j in zip(bars, [5, 0, 2, 4])]
    units = [dict(hp_source="unknown", name="knight") for _ in range(6)]
    units[3].update(hp_source="cache", hp_ratio=.5)
    counts = Counter()
    errors = dict(direct=[], cache=[], hp_drop_proxy=[])
    add_frame(counts, errors, bars, preds, units, list(range(6)), {2})
    report = summarize(counts, errors)
    assert counts["located_team"] == 4 and counts["wrong_owner"] == 2
    assert counts["direct_unknown_owner"] == counts["correct"] == 1
    assert report["coverage"]["rate"] == report["accuracy"]["rate"] == .25
    assert report["known_accuracy"]["rate"] == pytest.approx(1/3)
    assert report["mae"]["direct"]["pp"] == report["mae"]["hp_drop_proxy"]["pp"] == 3
    assert report["mae"]["cache"]["pp"] == 10 and not report["enough"]


@pytest.mark.parametrize("error,passes", [(.05, True), (.0500004, False)])
def test_mae_gate_before_display_rounding(error, passes):
    counts = Counter(frames=200, correct=200, correct_core=200, core=200, direct=200)
    report = summarize(counts, {"direct": [error]*200})
    assert report["mae"]["direct"]["pp"] == 5.
    assert report["point_targets"] is passes


def test_owner_order_is_not_assumed():
    u = dict(name="knight", x=2, y=3, enemy=False)
    event = dict(allies=[dict(name=n, tile_x=2, tile_y=3) for n in ("witch", "knight")], enemies=[])
    assert owner_map([u, dict(u, name="witch")], event) == [1, 0]
    assert owner_map([u, u], event) == [None, None]


def test_association_is_one_to_one_and_rejects_ties_and_wrong_side():
    unit = SimpleNamespace(unit=SimpleNamespace(name="knight"))
    state = SimpleNamespace(allies=[unit, unit], enemies=[unit])
    x, y = MUMU_FULLSCREEN.tile_to_device_xy(7, 14)
    bar = dict(box=[x+6, y-63, x+44, y-53], enemy=False, hp=.4)
    assert distance(bar["box"], unit, (7, 14)) == pytest.approx(0)
    assert not assign([bar], state, [(7, 14)]*3)
    assert not assign([bar], state, [(2, 1), (4, 4), (7, 14)])
    positions = [(7, 14), (7.9, 14), (7, 14)]
    second = dict(bar, box=[x-14, y-63, x+24, y-53])
    # The original forced pair costs 78.61 vs 80 for leaving one unmatched.
    assert not assign([bar, second], state, positions)
    second = dict(bar, box=[x-10, y-63, x+28, y-53])
    assert [p["unit"] for p in assign([bar, second], state, positions)] == [1, 0]


def test_medium_strip_prefers_musketeer_over_overlapping_minion():
    def unit(name):
        return SimpleNamespace(unit=SimpleNamespace(name=name))

    state = SimpleNamespace(allies=[unit("minion"), unit("musketeer")], enemies=[])
    x, y = MUMU_FULLSCREEN.tile_to_device_xy(7, 14)
    bar = dict(box=[x+6, y-50, x+44, y-40], enemy=False, hp=.4)
    assert assign([bar], state, [(7, 14)]*2)[0]["unit"] == 1


def test_global_margin_handles_competing_bars_and_forced_matches(monkeypatch):
    # Both strips have just one equally good owner, so neither may claim it.
    state = SimpleNamespace(allies=[0], enemies=[])
    bars = [dict(box=row, enemy=False) for row in ([10, 10], [11, 50])]
    monkeypatch.setattr("royale.m6_owner.distance", lambda box, unit, pos: box[unit])
    assert not assign(bars, state, [None])
    assert not assign(bars[::-1], state, [None])
    # The second strip forces the first to take unit 1 despite its row tie.
    state.allies.append(1)
    assert [p["unit"] for p in assign(bars, state, [None, None])] == [1, 0]
    bars[1]["box"] = [17, 18]
    assert not assign(bars, state, [None, None])


def test_missed_frame_keeps_denominator_and_legacy_is_separate():
    from royale.m6_assess import evaluate

    sample = [dict(id=0, game="test", frame_id=13)]
    bar = dict(box=[5, 80, 40, 90], enemy=False, hp=.25, owner=0, name="knight")
    labels = [dict(id=0, bars=[bar])]
    recorded = dict(allies=[dict(name="knight", tile_x=1, tile_y=3)], enemies=[])
    pred = dict(box=bar["box"], enemy=False, hp=.25, unit=0)
    unit = dict(name="knight", x=1, y=3, enemy=False, hp_source="rgb", hp_ratio=.25)
    event = dict(recorded=recorded, pts=3.4,
                 m53=dict(seen=False, units=[], direct=[]),
                 candidate=dict(seen=True, units=[unit], direct=[pred], legacy=[]))
    scores = evaluate(sample, labels, {("test", 13): event})["all"]
    assert scores["m53"]["counts"]["missed_state"] == 1
    assert scores["m53"]["coverage"]["rate"] == scores["legacy"]["coverage"]["rate"] == 0
    assert scores["candidate"]["accuracy"]["rate"] == 1
    assert not scores["candidate"]["enough"]
    with pytest.raises(ValueError, match="unpaired"):
        evaluate(sample, labels, {})


def test_shadow_pairing_and_deadlines():
    from royale.m6_shadow import stats

    base = dict(fid=1, pts=2., seen=True, tick=90, state_ms=10., action_ms=100.,
                proposal=dict(kind="wait"), inputs="old", other="same")
    trt = dict(base, inputs="new", action_ms=351., proposal=dict(kind="play", card="knight"))
    result = stats([dict(m53=base, candidate=trt)])
    assert result["changed_input"] == result["changed_action"] == result["new_over350"] == 1
    assert result["changed_non_hp"] == 0
    with pytest.raises(ValueError, match="Unpaired"):
        stats([dict(m53=base, candidate=dict(trt, pts=2.1))])


def test_scoring_checks_sealed_frames_and_direct_sources(tmp_path):
    from royale.m6_assess import verify_sources
    from royale.m6_sample import write

    handoff = tmp_path / "m6" / "blind"
    unit = dict(name="knight", tile_x=3, tile_y=8)
    state = dict(allies=[unit], enemies=[])
    sample = dict(game="2026-test", frame_id=12, sha256="png")
    branch = dict(units=[dict(hp_source="rgb")], direct=[dict(unit=0)])
    row = dict(pts=2., recorded=state, candidate=branch, m53=branch)
    pred = {("2026-test", 12): row}
    event = dict(frame_id=12, native_sha256="png", state=state, device_capture_s=2.)
    write(tmp_path / "2026-test/events.jsonl", [event])
    verify_sources(handoff, [sample], pred)
    with pytest.raises(ValueError, match="Changed event"):
        verify_sources(handoff, [dict(sample, sha256="other")], pred)
    branch["direct"] = []
    with pytest.raises(ValueError, match="Direct outputs"):
        verify_sources(handoff, [sample], pred)
