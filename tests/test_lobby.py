from types import SimpleNamespace

import numpy as np
import pytest
from clashroyalebuildabot.game import ScreenName, State
from clashroyalebuildabot.game.screens import ButtonDetection
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.towers import Towers

from royale.lobby import SHIFTS, review


def button(name, y=0.95, x=0.5):
    return ButtonDetection(name, x, y, 0.33, 0.11, 0.7)


def scene(screen=ScreenName.UNKNOWN, extra=()):
    return State([], [], 0, Towers(), Timer(), [], [], screen,
                 buttons=[button("battle_tab"), button("shop_tab"), *extra])


def test_review_maps_back_without_changing_original():
    image = np.zeros((652, 368, 3), np.uint8)
    image[500] = 255
    state = scene()
    shifts = iter(SHIFTS)

    def detect(view):
        y = 500 + next(shifts)
        assert view[y].min() == 255
        return [button("battle", y / 652)]

    result = review(image, state, SimpleNamespace(run=detect))
    assert result.screen == ScreenName.LOBBY
    assert result.buttons[-1].y == pytest.approx(500 / 652)
    assert len(state.buttons) == 2 and state.screen == ScreenName.UNKNOWN
    assert np.flatnonzero(image[:, 0, 0]).tolist() == [500]


@pytest.mark.parametrize("second", [
    [], [button("battle", 0.80, 0.58)],
    [button("battle", 0.80), button("close_x")],
    [button("battle", 0.80), button("battle", 0.81)],
])
def test_ambiguous_second_view_stays_unknown(second):
    state = scene()
    replies = iter([[button("battle", 0.78 + SHIFTS[0] / 652)], second])
    detector = SimpleNamespace(run=lambda _: next(replies))
    assert review(np.zeros((652, 368, 3), np.uint8), state, detector) is state


@pytest.mark.parametrize("state", [
    scene(extra=[button("cancel")]), scene(ScreenName.IN_GAME),
    scene(ScreenName.END_OF_GAME), scene(ScreenName.BYPASS_END_OF_GAME),
])
def test_no_second_pass_for_modal_or_known_screen(state):
    detector = SimpleNamespace(run=lambda _: pytest.fail("Unexpected second pass"))
    assert review(np.zeros((652, 368, 3), np.uint8), state, detector) is state
