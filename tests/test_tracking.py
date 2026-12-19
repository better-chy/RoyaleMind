import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.units import Position, UnitDetection, Units

from royale.vision import GameState, UnitState, OpponentTracker
from royale.tracking import EntityTracker


def test_match_by_team_class_distance_and_expire():
    frame = np.zeros((652, 368, 3), np.uint8)

    def unit(x):
        return UnitDetection(Units.CANNON, Position(0.91, x, 9))

    state = SimpleNamespace(allies=[unit(8), unit(12)], enemies=[unit(8)])
    tracker = EntityTracker()
    frame[333:337, 166:180] = (85, 190, 245)
    frame[333:337, 180:194] = (52, 80, 100)
    frame[333:337, 159:163] = 255
    a, b, c = tracker.update(state, frame, 0.0)
    assert a.hp_ratio == pytest.approx(0.5, abs=0.05)
    assert c.hp_ratio is None and b.hp_ratio is None
    state.allies = [unit(11), unit(9)]
    frame.fill(0)
    rows = tracker.update(state, frame, 0.2)
    assert [r.entity_id for r in rows] == [b.entity_id, a.entity_id, c.entity_id]
    assert (a.hp_source, a.hp_age_ms) == ("rgb", 0)
    assert (rows[1].hp_source, rows[1].hp_age_ms) == ("cache", 200)
    assert 0 < rows[1].hp_confidence < a.hp_confidence
    assert tracker.update(state, frame, 1.2)[1].entity_id != a.entity_id


def test_public_spends_are_causal_and_grouped():
    t = Timer(170, False)
    tracker = OpponentTracker()
    unit = UnitState("hog_rider", True, 2, 20, 0.9, 1)
    units = [unit, replace(unit, entity_id=2), replace(unit, entity_id=3, enemy=False)]
    before = tracker.update(0, t, units)
    assert not tracker.update(0.2, t, units).exposed
    after = tracker.update(0.4, t, units)
    assert after.elixir == pytest.approx(1 + 0.4 / 2.8, abs=0.001)
    assert after.exposed == ("hog_rider",) and not before.exposed
    assert tracker.update(0.6, t, units).plays == 1
    for i, spell in enumerate(("zap", "fireball", "the_log", "arrows")):
        final = tracker.update(i + 1, t, [], spells=(spell,))
    assert final.possible_hand == ("hog_rider",)
    assert final.plays == 5 and 0 <= final.elixir <= 10
    assert tracker.update(18, Timer(30, True), []).elixir == 10.0
    assert not tracker.update(0, t, []).exposed
    game = GameState(0.4, {}, (), (unit,), True, 5.0, 0.9, "bar", 170.0, False, after)
    data = json.loads(json.dumps(asdict(game)))
    assert GameState.restore(data) == game
    del data["opponent"]
    assert not GameState.restore(data).opponent.exposed


def test_missing_badge_only_with_recent_unambiguous_pixel_support():
    from royale.bars import _recover_strips
    rgb = np.zeros((652, 368, 3), np.uint8)
    rgb[302:305, 91:101] = (248, 60, 95)
    rgb[302:305, 101:111] = (85, 40, 64)
    rgb[305, 91:111] = (116, 20, 41)
    assert not list(_recover_strips(rgb, True, {}))
    anchor = (1, (90, 301, 110, 306), .6)
    [(box, (ratio, _), owner)] = _recover_strips(rgb, True, {3: anchor})
    assert box == (91, 301, 111, 306) and ratio == .5 and owner == 3
    assert not list(_recover_strips(rgb, True, {3: anchor, 4: anchor}))
    assert not list(_recover_strips(rgb, True, {3: (0, anchor[1], .6)}))
    assert not list(_recover_strips(rgb, True, {3: (1, anchor[1], .2)}))
    rgb[302:305, 91:101] = (85, 40, 64)
    assert not list(_recover_strips(rgb, True, {3: anchor}))


def test_narrow_badge_and_dim_last_hitpoint():
    from royale.bars import _recover_strips
    rgb = np.zeros((652, 368, 3), np.uint8)
    rgb[310:314, 86:90] = 235
    rgb[310:314, 92:102] = (84, 42, 63)
    rgb[310:314, 92] = (164, 50, 76)
    rgb[314, 92:102] = (117, 12, 30)
    [(_, (ratio, _), owner)] = _recover_strips(rgb, True, None)
    assert ratio == .1 and owner is None
    rgb[314, 92:102] = 0
    assert not list(_recover_strips(rgb, True, None))
