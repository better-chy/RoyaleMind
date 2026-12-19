from collections import Counter

import numpy as np
import pytest

from royale.m6_compare import paired, read_crop
from royale.m6_data import TRAIN, VAL, fmt, native_box, outside_hud, union
from royale.m6_eval import match, score
from royale.m6_native import find_bars, fit
from royale.m6_sample import DEV, choose


def test_games_and_clip_sampling():
    assert len(set(DEV + TRAIN + VAL)) == len(DEV + TRAIN + VAL)
    frames = [
        {
            "frame_id": i,
            "state": {
                "allies": [],
                "enemies": [0] * (5 if i in range(110, 120) else 0),
            },
        }
        for i in range(200)
    ]
    selected = choose(frames)
    assert len({r["frame_id"] for r in selected}) == 25
    assert [r["frame_id"] for r in selected if r["clip"]] == list(range(110, 120))
    assert selected == choose(frames)


def test_native_reference_and_yolo_crop():
    assert native_box([0, 0, 368, 652]) == [0, 0, 720, 1280]
    assert fmt((0, 0, 64, 720, 1024)) == "0 0.5000000 0.5000000 1.0000000 1.0000000"
    with pytest.raises(ValueError):
        fmt((0, 40, 20, 60, 28))
    assert not outside_hud((1, 375, 844, 393, 864))
    assert outside_hud((1, 375, 644, 393, 664))


def test_no_fill_not_a_reading():
    lit = np.zeros((4, 40), np.uint8)
    assert fit(lit, 255 - lit) is None
    lit[:, :7] = 255
    assert fit(lit, 255 - lit) == pytest.approx(7 / 40)
    assert fit(lit, np.zeros_like(lit)) is None
    with pytest.raises(ValueError):
        find_bars(np.zeros((652, 368, 3), np.uint8))


@pytest.mark.parametrize("enemy", [False, True])
def test_crop_has_to_supply_own_team_and_fraction(enemy):
    rgb = np.zeros((1280, 720, 3), np.uint8)
    box = [120, 300, 160, 310]
    assert read_crop(rgb, box) is None
    rgb[300:310, 120:160] = (110, 11, 22) if enemy else (0, 41, 100)
    rgb[302:308, 120:140] = (237, 59, 106) if enemy else (102, 192, 247)
    rgb[302:308, 140:160] = (97, 43, 65) if enemy else (55, 80, 134)
    assert read_crop(rgb, box) == {"box": box, "enemy": enemy, "hp": 0.5}
    assert read_crop(rgb, [120, 300, 121, 310]) is None


def test_bipartite_matching_and_no_duplicate_credit():
    a = {"box": [20, 90, 60, 100], "enemy": True, "hp": 0.4}
    b = dict(a, box=[36, 90, 76, 100])
    middle = dict(a, box=[28, 90, 68, 100])
    assert match([a, b], [middle, a]) == {0: 1, 1: 0}
    assert match([a], [dict(a, enemy=False)]) == {}
    assert len(match([a, b], [middle])) == 1
    assert union([a], [middle]) == [a]
    assert match([a], [{"box": a["box"]}]) == {0: 0}


def test_stage_accounting_and_paired_errors():
    bars = [
        {"box": [50 * i, 90, 50 * i + 40, 100], "enemy": True, "hp": 0.5}
        for i in range(4)
    ]
    row = {
        "bars": bars,
        "methods": {"assigned": bars[:1], "readable": bars[:2], "located": bars[:3]},
        "oracle": [[0.6, 0.7], [0.5, None], [None, 0.4], [None, None]],
    }
    assert score([row])["stages"] == Counter(
        assigned=1, readable=1, located=1, missing=1
    )
    assert paired([row]) == [1, 0.1, 0.2]


def test_upstream_link_diagnostics_do_not_join_teams_or_long_gaps():
    from royale.m6_tracks import consistency

    def frame(t, local, name, enemy=True):
        return {
            "pts": t,
            "units": [{"track": 0, "local": local, "name": name, "enemy": enemy}],
        }

    counts = consistency(
        [
            frame(0, 1, "a"),
            frame(0.1, 2, "b"),
            frame(0.2, 3, "b"),
            frame(0.3, 4, "b", False),
            frame(1.0, 5, "c", False),
        ]
    )
    assert counts == Counter(linked=2, split=2, rename=1, same_name=1, changed_side=1)


def test_stable_track_on_class_change_but_drop_estimates(monkeypatch):
    from royale.m6_identity import state_from
    from royale.tracking import EntityTracker

    def row(name, x, enemy=True):
        return {"x": x, "y": 11, "enemy": enemy, "name": name}

    def measure(image, state, *, previous, anchors):
        if image == 1:
            anchors[0] = (1, (20, 50, 44, 60), 0.45)
            return {0: (0.45, 0.9)}
        if image == 3:
            assert not previous
        return {}

    monkeypatch.setattr("royale.tracking.unit_health", measure)
    t = EntityTracker()
    a = state_from([row("knight", 8), row("knight", 9)])
    u, v = t.update(a, 1, 0, source_ids=[0, 5])
    w, z = t.update(a, 2, 0.1, source_ids=[5, 0])
    assert w.entity_id == v.entity_id and w.hp_ratio is None
    assert z.entity_id == u.entity_id and z.hp_ratio == 0.45
    changed = state_from([row("lava_pup", 9)])
    (unit,) = t.update(changed, 3, 0.2, source_ids=[0])
    assert unit.entity_id == u.entity_id and unit.hp_ratio is None
    (flipped,) = t.update(
        state_from([row("lava_pup", 9, False)]), 4, 0.3, source_ids=[0]
    )
    assert flipped.entity_id != unit.entity_id and flipped.hp_ratio is None
    with pytest.raises(ValueError):
        t.update(a, 5, 0.4, source_ids=[1, 1])
    with pytest.raises(ValueError):
        t.update(a, 5, 0.4, source_ids=[1])
    (reset,) = t.update(changed, 6, 1.5, source_ids=[0])
    assert reset.entity_id not in (u.entity_id, flipped.entity_id)
    (switched,) = t.update(changed, 7, 1.6)
    assert switched.entity_id != reset.entity_id


def test_detector_attachments_are_one_to_one():
    from royale.layout import MUMU_FULLSCREEN
    from royale.m6_compare import attach
    from royale.m6_identity import state_from

    state = state_from([{"x": 8, "y": 10, "name": "knight", "enemy": True}])
    x, y = MUMU_FULLSCREEN.tile_to_device_xy(8, 10)
    good = {"box": [x + 6, y - 68, x + 44, y - 58], "enemy": True, "hp": 0.45}
    assert attach([], state) == []
    assert attach([dict(good, enemy=False)], state) == []
    assert attach([good, good], state) == [dict(good, unit=0)]
