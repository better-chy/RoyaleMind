import math

import numpy as np
import pytest
from clashroyalebuildabot.game import game_data
from clashroyalebuildabot.game.towers import Tower, Towers

from royale import layout
from royale.state_adapter import CalibratedTowerHPReader


@pytest.mark.parametrize("profile,x", [(layout.MUMU_FULLSCREEN, 20), (layout.UPSTREAM_AVD, 27)])
def test_preview_alignment_preserves_input_and_hand(monkeypatch, profile, x):
    from clashroyalebuildabot.detectors import CardDetector
    from royale.state_adapter import CalibratedCardDetector

    monkeypatch.setattr(CardDetector, "__init__", lambda self, cards: None)
    monkeypatch.setattr(CardDetector, "run", lambda self, frame: ([], frame))
    image = np.arange(652 * 368 * 3, dtype=np.uint8).reshape(652, 368, 3)
    original = image.copy()
    _, aligned = CalibratedCardDetector([], profile).run(image)
    expected = original.copy()
    expected[610:645, 27:55] = original[610:645, x:x+28]
    np.testing.assert_array_equal(aligned, expected)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("name", ["mumu", "upstream"])
def test_layout_bidirectional_transforms(name):
    prof = layout.get_profile(name)
    left, top, right, bottom = prof.unit_view_box
    assert (right - left, bottom - top) == (352, 480)

    for tx in (0, 3, 8.5, 14, 17):
        for ty in (0, 6, 15.5, 24, 31):
            sx, sy = prof.tile_to_screenshot_xy(tx, ty)
            rtx, rty = prof.screenshot_xy_to_tile(sx, sy)
            assert rtx == pytest.approx(tx, abs=1e-9)
            assert rty == pytest.approx(ty, abs=1e-9)

            dx, dy = prof.tile_to_device_xy(tx, ty)
            dtx, dty = prof.device_xy_to_tile(dx, dy)
            assert dtx == pytest.approx(tx, abs=1e-9)
            assert dty == pytest.approx(ty, abs=1e-9)


def test_calibrated_tower_reader_level16_without_mutating_upstream(monkeypatch):
    orig_princess = tuple(game_data.TOWER_HITPOINTS["princess"])
    orig_king = tuple(game_data.TOWER_HITPOINTS["king"])

    now = [100.0]
    reader = CalibratedTowerHPReader(layout.MUMU_FULLSCREEN, clock=lambda: now[0])

    # Feed 2 frames where ally princesses read 4858 (Level 16) and enemy king reads None.
    fake_reads = {
        "left_enemy_princess": 1750,
        "right_enemy_princess": 1750,
        "left_ally_princess": 4858,
        "right_ally_princess": 4858,
        "enemy_king": None,
        "ally_king": None,
    }
    order = list(layout.MUMU_FULLSCREEN.tower_boxes)
    monkeypatch.setattr(reader._model, "read", lambda crops: [fake_reads[n] for n in order])

    blank = np.zeros((652, 368, 3), dtype=np.uint8)
    reader.run(blank)
    now[0] += 0.2
    towers = reader.run(blank)

    assert towers.left_ally_princess.hp == 4858
    assert towers.right_ally_princess.hp == 4858
    assert towers.left_ally_princess.level == 16
    assert towers.ally_king.level == 16
    assert towers.ally_king.hp == 7728

    # Upstream globals remain untouched.
    assert tuple(game_data.TOWER_HITPOINTS["princess"]) == orig_princess
    assert tuple(game_data.TOWER_HITPOINTS["king"]) == orig_king


def test_level16_preserves_observed_king_damage_when_inferring_level():
    reader = CalibratedTowerHPReader(layout.MUMU_FULLSCREEN)
    reader._first_hp.update(left_ally_princess=4858, right_ally_princess=4858)
    towers = reader._with_levels(Towers(ally_king=Tower(hp=7692)))
    assert towers.ally_king == Tower(hp=7692, level=16)
    assert layout.UPSTREAM_AVD.extra_king_hp_by_level == {}


def test_left_side_clan_badge_close_x_does_not_block_end_of_game():
    from clashroyalebuildabot.game import ScreenName
    from clashroyalebuildabot.game.screens import ButtonDetection
    from royale.state_adapter import CalibratedScreenDetector

    # Opponent clan badge at x=0.22 misclassified as close_x must not suppress BYPASS_END_OF_GAME.
    buttons = [
        ButtonDetection("ok", 0.50, 0.91, 0.28, 0.08, 0.96),
        ButtonDetection("close_x", 0.22, 0.29, 0.09, 0.06, 0.72),
    ]
    assert CalibratedScreenDetector._screen_from_buttons(buttons) == ScreenName.BYPASS_END_OF_GAME

    # Real modal close_x on the right (x=0.93) still blocks BYPASS_END_OF_GAME.
    modal = [
        ButtonDetection("ok", 0.50, 0.91, 0.28, 0.08, 0.96),
        ButtonDetection("close_x", 0.93, 0.12, 0.10, 0.06, 0.88),
    ]
    assert CalibratedScreenDetector._screen_from_buttons(modal) is None
