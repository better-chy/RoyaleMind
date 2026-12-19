import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest
from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play, tiles_for
from clashroyalebuildabot.game import ScreenName, State
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.towers import Towers, Tower
from clashroyalebuildabot.game.units import UnitDetection, Units, Position

from royale.bars import extract_bars
from royale.kata_adapter import adjust_tile
from royale.policies import Decision, review
from royale.recorder import Recorder
from royale.device import _encode_png


def battle():
    return State([], [], 10, Towers(), Timer(177, False),
                 [Cards.ICE_GOLEM, Cards.CANNON, Cards.HOG_RIDER, Cards.FIREBALL, Cards.THE_LOG],
                 [0, 1, 2, 3], ScreenName.IN_GAME)


def test_visible_strips_and_hidden_towers():
    rgb = np.zeros((652, 368, 3), np.uint8)
    s = battle()
    assert extract_bars(rgb, s)[0] == {}
    rgb[95:103, 73:115] = (240, 60, 90)
    rgb[403:411, 266:308] = (90, 185, 245)
    crops, counts = extract_bars(rgb, s)
    assert counts == {"towers": 2, "units": 0}
    assert set(crops) == {0, 3}
    for b in crops.values():
        assert len(base64.b64decode(b)) == 192
    s.towers = Towers(left_enemy_princess=Tower(0, 16))
    assert set(extract_bars(rgb, s)[0]) == {2}


def test_unit_strip_requires_badge_and_unique_association():
    s = battle()
    s.allies = [UnitDetection(Units.CANNON, Position(.91, 8, 9))] * 2
    rgb = np.zeros((652, 368, 3), np.uint8)
    rgb[333:337, 166:194] = (85, 190, 245)
    assert not extract_bars(rgb, s)[0]
    rgb[333:337, 159:163] = 255
    assert extract_bars(rgb, s)[1]["units"] == 1


def test_small_enemy_strip_needs_badge_and_cannot_leak_to_allies():
    from royale.bars import unit_health
    rgb = np.zeros((652, 368, 3), np.uint8)
    s = battle()
    soldier = UnitDetection(Units.SKELETON, Position(.92, 3, 12))
    s.enemies = [soldier]
    s.allies = [soldier]
    rgb[306:310, 92:97] = (229, 61, 86)
    rgb[306:310, 97:102] = (75, 36, 49)
    assert unit_health(rgb, s) == {}
    rgb[305:311, 83:89] = 231
    assert unit_health(rgb, s)[1][0] == pytest.approx(.5)
    assert set(unit_health(rgb, s)) == {1}
    rgb[306:310, 92:102] = (229, 61, 86)
    assert unit_health(rgb, s) == {}


def test_impact_flash_and_depleted_track():
    from royale.bars import unit_health
    rgb = np.zeros((652, 368, 3), np.uint8)
    state = battle()
    state.enemies = [UnitDetection(Units.HOG_RIDER, Position(.92, 3, 12))]
    rgb[305:311, 83:88] = 230
    rgb[306:310, 92:112] = (83, 38, 48)
    assert not unit_health(rgb, state)
    rgb[306:310, 92:102] = (252, 235, 243)
    assert unit_health(rgb, state)[0][0] == pytest.approx(.5, abs=.06)
    rgb[306:310, 93:102] = (83, 38, 48)
    assert 0 < unit_health(rgb, state)[0][0] < .1


def test_raised_tower_hud_needs_both_tracks_and_no_ordinary_tracks():
    from royale.bars import raised_enemy_hud
    rgb = np.zeros((652, 368, 3), np.uint8)
    rgb[83:88, 73:115] = (231, 59, 82)
    assert not raised_enemy_hud(rgb)
    rgb[83:88, 266:308] = (231, 59, 82)
    assert raised_enemy_hud(rgb)
    assert extract_bars(rgb, battle())[1]["towers"] == 2
    rgb[98:103, 266:308] = (231, 59, 82)
    assert not raised_enemy_hud(rgb)


def test_enemy_tower_height_is_anchored_to_track():
    from royale.bars import _tower_box, TOWERS
    rgb = np.zeros((652, 368, 3), np.uint8)
    name = "left_enemy_princess"
    rgb[94:96, 74:114] = (240, 60, 90)
    assert _tower_box(rgb, name, TOWERS[name]) == (73, 90, 115, 98)
    assert extract_bars(rgb, battle())[1]["towers"] == 1


def test_native_scope_and_hash(tmp_path):
    rgb = np.zeros((1280, 720, 3), np.uint8)
    rgb[185:202, 143:225] = (232, 60, 82)
    assert extract_bars(rgb, battle())[1]["towers"] == 1
    rec = Recorder(tmp_path, dict(native_frames=True, native_scope="in_game"))
    rec.visualizer = SimpleNamespace(run=lambda *args: None)
    try:
        frame = np.zeros((652, 368, 3), np.uint8)
        rec.record(frame, None)
        rec.record(frame, battle(), native_png=_encode_png(rgb))
        with pytest.raises(ValueError):
            rec.record(frame, battle())
    finally:
        rec.close()
    first, second = map(json.loads, (rec.path / "events.jsonl").read_text().splitlines())
    assert "native_image" not in first and len(second["native_sha256"]) == 64
    assert (rec.path / second["native_image"]).is_file()


LOGITS = {"x_logits": [0.] * 18, "y_logits": [0.] * 32}


@pytest.mark.parametrize("x,y,target", [
    (4, 15, (4, 14)), (13, 0, (13, 1)), (13, 6, (12, 6)), (3, 6, None),
    (8, 2, None), (4, 18, None), (12, 25, None), (10, 14, (10, 14)),
])
def test_board_edges(x, y, target):
    s = battle()
    play = Play(1, x, y)
    result, details = adjust_tile(play, s, LOGITS)
    if target is None:
        assert result is None and details["correction"] == "abstain"
    else:
        assert result == Play(1, *target)
        assert review(s, Decision(result))["kind"] == "play"


def test_exhaustive_placement_constraints():
    for towers in [Towers(), Towers(left_enemy_princess=Tower(0, 16))]:
        s = battle()
        s.towers = towers
        for slot in (0, 1, 2, 3):
            legal = {tuple(pair) for pair in tiles_for(s.cards[slot+1], s)}
            for x in range(18):
                for y in range(32):
                    play = Play(slot, x, y)
                    out, details = adjust_tile(play, s, LOGITS)
                    if (x, y) in legal:
                        assert play == out and not details
                    elif out is not None:
                        assert (out.tile_x, out.tile_y) in legal
                        assert slot in (0, 1) and out.hand_index == slot
                        assert abs(x-out.tile_x) + abs(y-out.tile_y) == 1
                        assert (y < 16) == (out.tile_y < 16)
                    else:
                        assert details["correction"] == "abstain"


def test_logit_order_uses_inverted_y_and_does_not_mask_bad_cards():
    s = battle()
    scores = {k: list(v) for k, v in LOGITS.items()}
    scores["y_logits"][31-4] = 9
    assert adjust_tile(Play(0, 2, 5), s, scores)[0] == Play(0, 2, 4)
    s.elixir = 0
    play = Play(0, 2, 5)
    assert adjust_tile(play, s, scores) == (play, {})


def test_slot_control_maps_feedback_and_decision_without_mutating_input(monkeypatch):
    from royale.ablation import SlotControl
    from royale.kata_adapter import DECK
    from royale.policies import Observation, Receipt

    def call(op, **fields):
        if op == "step":
            assert fields["obs"]["cards"] == [4, 10, 2, 3, 0]
            assert fields["obs"]["previous"]["card_id"] == 4
            return dict(fields, raw=None, action=[3, 4, 19, 2], history=1, forward_ms=1.)
    monkeypatch.setattr("royale.kata_adapter.unit_ids", lambda: {"king-tower": 0, "queen-tower": 1})
    s = battle()
    model = SlotControl(list(DECK), bridge=SimpleNamespace(call=call))
    model.start("game")
    model.feedback(Receipt(1, Play(0, 6, 9), "confirmed"))
    model.observe(Observation(1, s, .2))
    assert model.decide().play == Play(1, 4, 12)
    assert model.decide().details["raw"] == [2, 4, 19, 2]
    assert s.cards == battle().cards and s.ready == battle().ready
