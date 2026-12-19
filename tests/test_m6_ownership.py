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
    assert [p["unit"] for p in assign([bar, second], state, positions)] == [1, 0]
