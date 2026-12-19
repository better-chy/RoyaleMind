from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from royale.deployments import LiveDeployments


@dataclass
class History:
    gate: np.ndarray
    micro_action_count: np.ndarray
    action_mask: np.ndarray
    target_cell: np.ndarray
    source_position: np.ndarray

    @classmethod
    def empty(cls):
        return cls(np.array([0]), np.array([0]), np.zeros((1, 2), bool),
                   np.full((1, 2), -1), np.zeros((1, 2, 2)))


FIRST = [0, 3, 12]
SECOND = [1, 3, 11]


def stage():
    h = History.empty()
    h.gate[:] = 1
    h.micro_action_count[:] = 2
    h.action_mask[:] = True
    h.target_cell[:] = [219, 201]
    h.source_position[0, 1] = [3, 11]
    t = SimpleNamespace(_previous_action=h, _empty_previous_action=History.empty)
    game = dict(captured_s=1., hand_stable=True, elixir=6., cards=[
        dict(base_id=name, form="normal", cost=cost, ready=True)
        for name, cost in [("ice_spirit", 1), ("skeletons", 1), ("hog_rider", 4)]
    ])
    seq = LiveDeployments()
    seq.stage(t, 90, game, [FIRST, SECOND])
    assert t._previous_action.micro_action_count.item() == 0
    game.update(captured_s=1.5, elixir=5.)
    return seq, t, game, {"1": {"row_major": np.ones((32, 18), bool)}}


def test_confirmed_prefix_only_and_no_duplicate():
    seq, t, game, masks = stage()
    assert seq.process(t, game, {}, None, False)[0] is None
    assert not t._previous_action.action_mask.any()
    play, info = seq.process(t, game, masks, dict(action=FIRST, status="confirmed"), True)
    assert play == SECOND and info["sequence_tick"] == 90
    np.testing.assert_array_equal(t._previous_action.action_mask, [[True, False]])
    np.testing.assert_array_equal(t._previous_action.target_cell, [[219, -1]])
    assert seq.process(t, game, {}, None, False)[0] is None
    play, info = seq.process(t, game, masks, dict(action=SECOND, status="confirmed"), True)
    assert play is None and info["receipt_index"] == 1
    np.testing.assert_array_equal(t._previous_action.target_cell, [[201, -1]])
    np.testing.assert_array_equal(t._previous_action.source_position[0, 0], [3, 11])
    assert seq.pending is None


@pytest.mark.parametrize("case", ["timeout", "slot", "form", "elixir", "tile", "stale",
                                  "screen", "blocked", "expired", "unstable", "unready"])
def test_no_unsafe_retry(case):
    seq, t, game, masks = stage()
    receipt = dict(action=FIRST, status="confirmed")
    if case in ("timeout", "screen"):
        receipt["status"] = "timeout" if case == "timeout" else "unresolved"
    if case == "slot":
        game["cards"][2]["base_id"] = "fireball"
    if case == "form":
        game["cards"][2]["form"] = "hero"
    if case == "elixir":
        game["elixir"] = 3.
    if case == "tile":
        masks["1"]["row_major"][11, 3] = False
    if case == "stale":
        receipt = None
    if case == "expired":
        game["captured_s"] = 2.5
    if case == "unstable":
        game["hand_stable"] = False
    if case == "unready":
        game["cards"][2]["ready"] = False
    assert seq.process(t, game, masks, receipt, case != "blocked")[0] is None
    assert seq.pending is None
    assert t._previous_action.micro_action_count.item() == int(case not in ("timeout", "screen", "stale"))
    assert seq.process(t, game, masks, None, True)[0] is None


def test_wrong_confirmation_fails_closed():
    seq, t, game, masks = stage()
    with pytest.raises(ValueError, match="does not match"):
        seq.process(t, game, masks, dict(action=SECOND, status="confirmed"), True)
    assert seq.pending is None and not t._previous_action.action_mask.any()
