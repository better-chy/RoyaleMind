import json
import sys
import threading
from types import SimpleNamespace

import pytest
from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play
from clashroyalebuildabot.game import ScreenName, State
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.towers import Towers, Tower
from clashroyalebuildabot.game.units import Position, UnitDetection, Units

from royale import __main__ as cli
from royale.evaluation import game_stream, restore, summary
from royale.kata_adapter import DECK, Features, KataPolicy, decode
from royale.policies import Decision, Observation, Receipt, Rules, Session, review
from royale.recorder import observation
from royale.shadow import Shadow


LABELS = {"king-tower": 0, "queen-tower": 1, "mini-pekka": 66, "archer": 35}


def state():
    return State(
        [UnitDetection(Units.MINIPEKKA, Position(.9, 7, 0))],
        [UnitDetection(Units.ARCHER, Position(.8, 17, 31))],
        6, Towers(left_enemy_princess=Tower(1000, 10)),
        Timer(177, False), [Cards.SKELETONS, Cards.HOG_RIDER, Cards.CANNON, None, Cards.THE_LOG],
        [0, 1, 3], ScreenName.IN_GAME,
    )


def test_sparse_features_and_restore():
    s = state()
    assert observation(restore(observation(s))) == observation(s)
    features = Features(LABELS)
    data, missing = features.encode(Observation(1, s, 5.), Play(3, 2, 7))
    assert data["units"][-2:] == [[66, 0, 7, 31], [35, 1, 17, 0]]
    assert len(data["units"]) == 8 and not missing
    assert data["cards"] == [8, 3, 0, 1, 10]
    assert data["previous"] == {"card_id": 4, "xy": [2, 24]}
    assert data["time"] == 3 and data["rtg"] == 3
    s.timer = Timer(60, True)
    s.towers = Towers(left_enemy_princess=Tower(0, 10))
    data, _ = features.encode(Observation(2, s, 7.), None)
    assert data["time"] == 240 and data["rtg"] == 1
    assert data["previous"] == {"card_id": 0, "xy": None}
    assert len(data["units"]) == 7


def test_kata_towers_use_training_sprite_cells_only():
    s = state()
    play = Play(0, 3, 6)
    data, _ = Features(LABELS).encode(Observation(1, s, 0.), play)
    assert data["units"][:6] == [
        [1, 1, 3, 5], [1, 1, 14, 5], [1, 0, 3, 24], [1, 0, 14, 24],
        [0, 1, 9, 1], [0, 0, 9, 28],
    ]
    assert data["previous"]["xy"] == [3, 25]
    assert decode([1, 3, 25, 0], 6) == play
    s.towers = Towers(left_enemy_princess=Tower(0, 10))
    after, _ = Features(LABELS).encode(Observation(2, s, .2), None)
    assert after["units"] == data["units"][1:]


def test_missing_class_and_empty_slot_do_not_become_cannon():
    features = Features({"king-tower": 0, "queen-tower": 1})
    obs, missing = features.encode(Observation(3, state(), None), None)
    assert missing == {"archer": 1, "minipekka": 1}
    assert obs["units"][-1][0] == -1
    assert review(state(), Decision(Play(2, 0, 1)))["reason"] == "bad_hand_index"


@pytest.mark.parametrize("slot,x,y", [(1, 0, 0), (4, 17, 31), (2, 8, 16)])
def test_slot_and_tile_conventions(slot, x, y):
    assert decode([slot, x, y, 8], 9) == Play(slot-1, x, 31-y)
    assert decode([slot, x, y, 20], 9) is None
    assert decode([slot, x, y, 9], 10) == Play(slot-1, x, 31-y)


@pytest.mark.parametrize("bad", [[0, 2, 6, 0], [1, 18, 2, 0], [4, 0, 32, 0],
                                 [1, 3, 6, 21], [True, 3, 6, 0], [1, 3, 6]])
def test_bad_output_rejected(bad):
    with pytest.raises(ValueError):
        decode(bad, 10)


class FakeBridge:
    def __init__(self):
        self.calls = []
        self.closed = False

    def call(self, op, **fields):
        self.calls.append((op, fields))
        return {**fields, "action": [1, 4, 19, 0], "history": 1, "forward_ms": 4.5}

    def close(self):
        self.closed = True


def test_no_shadow_self_feedback_and_episode_reset(monkeypatch):
    monkeypatch.setattr("royale.kata_adapter.unit_ids", lambda: LABELS)
    bridge = FakeBridge()
    session = Session(KataPolicy(list(DECK), bridge))
    s = state()
    assert session.step(Observation(1, s, .2))["kind"] == "play"
    assert session.step(Observation(2, s, .4), decide=False) is None
    assert bridge.calls[-1][1]["obs"]["previous"]["card_id"] == 0
    with pytest.raises(ValueError):
        session.step(Observation(2, s, .4))
    session.step(Observation(3, s, .6), Receipt(3, Play(1, 2, 4), "confirmed"))
    assert bridge.calls[-1][1]["obs"]["previous"]["card_id"] == 2
    s.screen = ScreenName.UNKNOWN
    session.step(Observation(4, s, .8))
    assert session.active
    s.screen = ScreenName.LOBBY
    session.step(Observation(5, s, 1.))
    assert not session.active
    session.step(Observation(6, state(), 1.2))
    assert bridge.calls[-1][1]["obs"]["previous"]["card_id"] == 0
    assert session.games == 2
    session.close()
    assert [op for op, _ in bridge.calls].count("end") == 2 and bridge.closed


def test_game_stream_no_future_action_leak():
    game = dict(start_frame=1, end_frame=3, excluded_frames=[3], actions_count=3,
                confirmed_plays=2, in_game_frames=3)
    rows = [dict(frame_id=i, device_capture_s=i*.2, state={"screen":"in_game"},
                 action=dict(kind="play", card=str(i), hand_index=i, tile_x=7, tile_y=8),
                 play_event=None if i==1 else dict(kind="confirmed", card=str(i-1)))
            for i in (1, 2, 3)]
    receipts = [r for _, r in game_stream(game, rows)]
    assert receipts == [None, Receipt(2, Play(1, 7, 8), "confirmed"),
                        Receipt(3, Play(2, 7, 8), "confirmed")]
    rows[-1]["device_capture_s"] = .1
    with pytest.raises(ValueError):
        list(game_stream(game, rows))


def test_bounded_shadow_isolation_and_drops(tmp_path):
    release = threading.Event()
    entered = threading.Event()

    def choose(s):
        s.cards.clear()
        entered.set()
        release.wait(3)
        return None

    path = tmp_path / "shadow.jsonl"
    worker = Shadow(Rules(SimpleNamespace(choose=choose)), path, capacity=1)
    obs = Observation(1, state(), 2.)
    try:
        assert worker.submit(1, obs, None) == "queued"
        assert entered.wait(2)
        assert obs.state.cards
        assert worker.submit(2, obs, None) == "queued"
        assert worker.submit(3, obs, None) == "dropped"
    finally:
        release.set()
        worker.close()
    assert [json.loads(l)["game"] for l in path.read_text().splitlines()] == [1, 2]
    assert worker.dropped == 1 and worker.failed is None


def test_shadow_exception_contained(tmp_path):
    worker = Shadow(Rules(SimpleNamespace(choose=lambda s: 1/0)), tmp_path / "shadow.jsonl")
    worker.submit(1, Observation(1, state(), None), None)
    worker.close()
    assert worker.failed == "ZeroDivisionError"
    assert worker.submit(1, Observation(2, state(), None), None) == "disabled"


def test_distinct_policies_before_device(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["royale", "run", "--serial", "fake", "--policy", "crbab",
                                      "--shadow-policy", "scoring"])
    monkeypatch.setattr(cli.device, "probe", lambda *_: pytest.fail("unexpected device"))
    with pytest.raises(SystemExit):
        cli.main()


def test_metrics_denominators():
    s = state()
    decisions = [Decision(), Decision(Play(0, 2, 13)), Decision(Play(2, 4, 9)),
                 Decision(Play(1, 4, 24))]
    result = summary([{"x": dict(review(s, d), policy_ms=.5)} for d in decisions], "x")
    assert result["legal_per_frame"] == .25
    assert result["legal_per_attempt"] == 1/3
    assert result["affordable_per_attempt"] == 2/3
