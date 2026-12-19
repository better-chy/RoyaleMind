"""No model import or device is needed for the adapter contracts."""

from dataclasses import replace

import pytest
from clashroyalebuildabot import Cards
from clashroyalebuildabot.game import State, ScreenName
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.towers import Towers, Tower

from royale.__main__ import main
from royale.firstlight_adapter import FirstLightPolicy, DecisionClock, encode
from royale.kata_adapter import DECK
from royale.policies import Observation, Session, make_policy
from royale.runner import MatchRunner
from royale.vision import CardState, GameState


def frame(i, t=0.0):
    cards = [Cards.ICE_SPIRIT, Cards.HOG_RIDER, Cards.FIREBALL, Cards.CANNON, None]
    state = State([], [], 4, Towers(), Timer(175, False), cards, [0, 1, 2], ScreenName.IN_GAME)
    hand = tuple(
        CardState(c.name if c else None, "normal", c.cost if c else None, slot in state.ready, 0.9, 3)
        for slot, c in enumerate(cards, -1)
    )
    state.vision = GameState(t, {}, hand, (), True, 4.2, 0.9, "bar", 175, False)
    return Observation(i, state, t)


class Bridge:
    def __init__(self):
        self.calls = []
        self.actions = [[0, 3, 14]]

    def call(self, op, **data):
        self.calls.append((op, data))
        if op == "step":
            return dict(match=data["match"], tick=data["tick"], actions=self.actions)
        return {}

    def close(self):
        pass


def test_legal_tiles_own_side_enemy_ruins_and_slot_lock():
    obs = frame(1)
    masks = encode(obs)["masks"]

    def allowed(slot, x, y):
        return bool(int(masks[slot], 16) & (1 << (18 * y + x)))

    assert set(masks) == {"0", "1", "2"}
    assert allowed("0", 3, 14) and not allowed("0", 3, 6)
    assert allowed("1", 3, 25) and not allowed("0", 3, 25)
    assert not allowed("0", 3, 16)
    obs.state.towers = Towers(left_enemy_princess=Tower(0, 16))
    masks = encode(obs)["masks"]
    assert allowed("0", 3, 16)
    obs.state.elixir = 3
    assert set(encode(obs)["masks"]) == {"2"}
    obs.state.vision = replace(obs.game_state, hand_stable=False)
    assert encode(obs)["masks"] == {}


def test_causal_clock_and_mid_match():
    clock = DecisionClock()
    assert [
        clock.sample(frame(i, t).game_state) for i, t in enumerate((0.0, 0.20, 0.25, 0.49, 0.53, 1.28))
    ] == [100, None, 105, None, 110, 125]
    assert DecisionClock().sample(replace(frame(1).game_state, time_left=43.0)) == 2740
    assert DecisionClock().sample(replace(frame(1).game_state, time_left=90.0, overtime=True)) == 4200


@pytest.mark.parametrize("variant", ["general", "active_il"])
def test_session_reset_wait_and_no_repeat(variant):
    bridge = Bridge()
    session = Session(FirstLightPolicy(list(DECK), variant, bridge))
    assert session.step(frame(1))["card"] == "hog_rider"
    assert session.step(frame(2, 0.2))["skipped"] == "clock"
    bridge.actions = []
    result = session.step(frame(3, 0.4))
    assert result["kind"] == "wait" and result["variant"] == variant
    session.start("next")
    assert session.step(frame(1))["tick"] == 100
    session.close()
    assert [op for op, _ in bridge.calls] == ["start", "step", "step", "end", "start", "step", "end"]


def test_sampling_seed_sent_each_match_and_default_stays_read_only():
    bridge = Bridge()
    p = FirstLightPolicy(list(DECK), bridge=bridge, sample=True, seed=17)
    assert p.read_only
    p.start("first")
    p.start("second")
    assert [(m["sample"], m["seed"]) for op, m in bridge.calls if op == "start"] == [(True, 17)] * 2
    p.close()


def test_confirmation_frames_advance_memory_with_wait_only():
    bridge = Bridge()
    bridge.actions = []
    session = Session(FirstLightPolicy(list(DECK), bridge=bridge))
    obs = frame(1)
    assert session.step(obs, decide=False) is None
    assert bridge.calls[-1][1]["masks"] == {}
    assert obs.allow_play
    session.step(frame(2, .25))
    assert bridge.calls[-1][1]["masks"]
    session.close()


def test_bad_action_or_stale_response():
    bridge = Bridge()
    session = Session(FirstLightPolicy(list(DECK), bridge=bridge))
    bridge.actions = [[0, -1, 9]]
    with pytest.raises(ValueError, match="Invalid"):
        session.step(frame(1))
    bridge.call = lambda *a, **kw: dict(match="other", tick=110)
    with pytest.raises(RuntimeError, match="Stale"):
        session.step(frame(2, 0.51))


def test_live_control_rejected_before_probe(monkeypatch):
    monkeypatch.setattr("sys.argv", ["royale", "run", "--serial", "offline", "--policy", "firstlight"])
    monkeypatch.setattr("royale.device.probe", lambda *a: pytest.fail("device contacted"))
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    with pytest.raises(ValueError, match="Read-only"):
        MatchRunner(
            policy=FirstLightPolicy(list(DECK), bridge=Bridge()),
            device=None,
            state_reader=None,
            profile=None,
            recorder=None,
            config=None,
            foreground_check=None,
        )


def test_factory(monkeypatch):
    monkeypatch.setattr("royale.firstlight_adapter.Bridge", lambda variant: Bridge())
    p = make_policy("firstlight", list(DECK), "active_il")
    assert p.read_only and p.variant == "active_il" and p.match is None
    p.close()
    p_live = make_policy("firstlight", list(DECK), "active_il", allow_experimental=True)
    assert (not p_live.read_only) and p_live.variant == "active_il" and p_live.match is None
    p_live.close()


def test_live_receipt_carries_across_clock_skip_once():
    from clashroyalebuildabot.bot.plays import Play
    from royale.policies import Receipt
    bridge = Bridge()
    session = Session(FirstLightPolicy(list(DECK), bridge=bridge, read_only=False))
    bridge.actions = [[0, 3, 14], [1, 6, 20]]
    assert session.step(frame(1))["card"] == "hog_rider"
    assert bridge.calls[0][1]["live"]
    receipt = Receipt(2, Play(0, 3, 14), "confirmed")
    assert session.step(frame(2, .15), receipt)["skipped"] == "clock"
    bridge.actions = [[1, 6, 20]]
    assert session.step(frame(3, .3))["card"] == "fireball"
    assert bridge.calls[-1][1]["receipt"] == {"action": [0, 3, 14], "status": "confirmed"}
    bridge.actions = []
    session.step(frame(4, .6), decide=False)
    assert bridge.calls[-1][1]["receipt"] is None
    assert not bridge.calls[-1][1]["allow_play"]
    session.policy.feedback(Receipt(5, Play(1, 6, 20), "timeout"))
    session.start("next")
    assert session.step(frame(1))["kind"] == "wait"
    assert bridge.calls[-1][1]["receipt"] is None
    session.close()


def test_interruption_after_early_confirmation_locks_continuation_only():
    from clashroyalebuildabot.bot.plays import Play
    from royale.policies import Receipt
    bridge = Bridge()
    session = Session(FirstLightPolicy(list(DECK), bridge=bridge, read_only=False))
    bridge.actions = [[0, 3, 14], [1, 6, 20]]
    session.step(frame(1))
    session.step(frame(2, .1), Receipt(2, Play(0, 3, 14), "confirmed"))
    session.policy.interrupt_pending()
    bridge.actions = []
    session.step(frame(3, .25))
    packet = bridge.calls[-1][1]
    assert packet["receipt"]["status"] == "confirmed"
    assert not packet["masks"] and not packet["allow_play"]
    session.step(frame(4, .5))
    assert bridge.calls[-1][1]["masks"]
    session.close()
