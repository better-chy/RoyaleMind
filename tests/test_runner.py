from types import SimpleNamespace

import numpy as np
from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play
from clashroyalebuildabot.game import ScreenName, State
from clashroyalebuildabot.game.screens import ButtonDetection
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.towers import Towers

from royale import layout
from royale.runner import MatchRunner, RunnerConfig
from royale.scrcpy import ScrcpyFrame
from royale.policies import Rules
from royale.shadow import Shadow


def _btn(name: str, x: float = 0.5, y: float = 0.78, conf: float = 0.8) -> ButtonDetection:
    return ButtonDetection(name, x, y, 0.3, 0.1, conf)


def _state(screen: ScreenName, *, buttons=(), elixir: int = 8, cards=None, ready=None) -> State:
    return State(
        allies=[],
        enemies=[],
        elixir=elixir,
        towers=Towers(),
        timer=Timer(150.0, False),
        cards=cards if cards is not None else [],
        ready=ready if ready is not None else [],
        screen=screen,
        buttons=list(buttons),
    )


class FakeDevice:
    def __init__(self, frame_ages_s: list[float], now_fn):
        self._ages = iter(frame_ages_s)
        self._now = now_fn
        self.clicks: list[tuple[float, float]] = []
        self.taps: list[list[tuple[float, float]]] = []
        self.closed = False
        self.last_native_frame = None
        self._seq = 0

    def take_screenshot(self):
        age = next(self._ages, 0.01)
        self._seq += 1
        ts_ns = int((self._now() - age) * 1e9)
        self.last_native_frame = ScrcpyFrame(
            rgb_native=np.zeros((1280, 720, 3), dtype=np.uint8),
            received_ns=ts_ns,
            pts_us=self._seq * 200_000,
            seq=self._seq,
            width=720,
            height=1280,
        )
        return np.zeros((652, 368, 3), dtype=np.uint8)

    def click(self, x, y):
        self.clicks.append((x, y))

    def tap_sequence(self, points, gap_s=0.08):
        self.taps.append(list(points))

    def close(self):
        self.closed = True


class FakeRecorder:
    def __init__(self):
        self.events = []
        self.closed = False

    def record(self, image, state, **details):
        self.events.append({"screen": state.screen.value if state else None, **details})

    def close(self):
        self.closed = True


class FakeReader:
    def __init__(self, states):
        self._states = iter(states)
        self.recorded_plays = []
        self.closed = False

    def run(self, image):
        return next(self._states)

    def record_play(self, card, tile_x, tile_y, now):
        self.recorded_plays.append((card.name, tile_x, tile_y))

    def close(self):
        self.closed = True


def test_full_single_game_closed_loop_with_debounce():
    t = [100.0]

    def clock():
        return t[0]

    def clock_ns():
        return int(t[0] * 1e9)

    def sleep(dt):
        t[0] += dt

    hand_before = [Cards.SKELETONS, Cards.HOG_RIDER, Cards.MUSKETEER, Cards.CANNON, Cards.FIREBALL]
    hand_after = [Cards.ICE_SPIRIT, Cards.SKELETONS, Cards.MUSKETEER, Cards.CANNON, Cards.FIREBALL]
    states = [
        # 3 lobby frames -> click Battle on frame 3 only
        _state(ScreenName.LOBBY, buttons=[_btn("battle", 0.5, 0.78)]),
        _state(ScreenName.LOBBY, buttons=[_btn("battle", 0.5, 0.78)]),
        _state(ScreenName.LOBBY, buttons=[_btn("battle", 0.5, 0.78)]),
        # 1 loading frame
        _state(ScreenName.UNKNOWN),
        # In-game: play Hog Rider on frame 5, confirm landed on frame 6 (elixir dropped)
        _state(ScreenName.IN_GAME, elixir=8, cards=hand_before, ready=[0, 1, 2, 3]),
        _state(ScreenName.IN_GAME, elixir=4, cards=hand_after, ready=[0, 1, 2, 3]),
        # 3 end-of-game frames -> click OK on frame 3 only
        _state(ScreenName.BYPASS_END_OF_GAME, buttons=[_btn("ok", 0.5, 0.90)]),
        _state(ScreenName.BYPASS_END_OF_GAME, buttons=[_btn("ok", 0.5, 0.90)]),
        _state(ScreenName.BYPASS_END_OF_GAME, buttons=[_btn("ok", 0.5, 0.90)]),
        # Back in lobby: 3 frames -> game completed = 1 -> clean exit without clicking Battle again!
        _state(ScreenName.LOBBY, buttons=[_btn("battle", 0.5, 0.78)]),
        _state(ScreenName.LOBBY, buttons=[_btn("battle", 0.5, 0.78)]),
        _state(ScreenName.LOBBY, buttons=[_btn("battle", 0.5, 0.78)]),
    ]
    play_calls = [0]

    def choose(state):
        play_calls[0] += 1
        return Play(hand_index=0, tile_x=3, tile_y=14) if play_calls[0] == 1 else None

    dev = FakeDevice([0.02] * len(states), clock)
    reader = FakeReader(states)
    rec = FakeRecorder()
    cfg = RunnerConfig(expected_package="nullsroyale.rel.free", max_games=1, fps=5.0)
    runner = MatchRunner(
        device=dev,
        state_reader=reader,
        policy=SimpleNamespace(choose=choose),
        profile=layout.MUMU_FULLSCREEN,
        recorder=rec,
        config=cfg,
        foreground_check=lambda: "nullsroyale.rel.free",
        clock=clock,
        clock_ns=clock_ns,
        sleep=sleep,
    )
    res = runner.run()

    assert res.stop_reason == "completed_max_games"
    assert res.games_completed == 1
    assert res.plays_submitted == 1
    assert res.plays_confirmed == 1
    assert res.plays_timed_out == 0
    # Only 2 menu clicks total: 1 Battle + 1 OK (no second Battle!)
    assert len(dev.clicks) == 2
    assert dev.clicks[0] == (360.0, 0.78 * 1280)
    assert dev.clicks[1] == (360.0, 0.90 * 1280)
    # Calibrated MuMu tile coordinates used for Hog Rider at (3, 14)
    assert len(dev.taps) == 1
    expected_tile = layout.MUMU_FULLSCREEN.tile_to_device_xy(3, 14)
    assert dev.taps[0][1] == expected_tile
    assert reader.recorded_plays == [("hog_rider", 3, 14)]
    assert dev.closed and reader.closed and rec.closed


def test_stale_frame_blocks_actions_and_foreground_change_stops():
    t = [50.0]
    clock = lambda: t[0]
    clock_ns = lambda: int(t[0] * 1e9)
    sleep = lambda dt: t.__setitem__(0, t[0] + dt)

    hand = [Cards.SKELETONS, Cards.HOG_RIDER, Cards.MUSKETEER, Cards.CANNON, Cards.FIREBALL]
    states = [
        _state(ScreenName.IN_GAME, elixir=8, cards=hand, ready=[0, 1, 2, 3]),
        _state(ScreenName.IN_GAME, elixir=8, cards=hand, ready=[0, 1, 2, 3]),
    ]
    # Frame 1 is stale (0.50s > 0.35s); frame 2 is fresh but foreground switched!
    dev = FakeDevice([0.50, 0.02], clock)
    reader = FakeReader(states)
    rec = FakeRecorder()
    fg_seq = iter(["nullsroyale.rel.free", "com.android.launcher"])
    runner = MatchRunner(
        device=dev,
        state_reader=reader,
        policy=SimpleNamespace(choose=lambda s: Play(0, 3, 14)),
        profile=layout.MUMU_FULLSCREEN,
        recorder=rec,
        config=RunnerConfig(expected_package="nullsroyale.rel.free", max_action_frame_age_s=0.35),
        foreground_check=lambda: next(fg_seq),
        clock=clock,
        clock_ns=clock_ns,
        sleep=sleep,
    )
    res = runner.run()
    assert res.stop_reason == "foreground_changed:com.android.launcher"
    assert res.stale_frames_skipped == 1
    assert dev.taps == []
    assert dev.closed


def test_consecutive_play_timeouts_circuit_breaker_and_no_same_frame_retry():
    t = [0.0]
    clock = lambda: t[0]
    clock_ns = lambda: int(t[0] * 1e9)
    sleep = lambda dt: t.__setitem__(0, t[0] + dt)

    hand = [Cards.SKELETONS, Cards.HOG_RIDER, Cards.MUSKETEER, Cards.CANNON, Cards.FIREBALL]
    # 30 identical in-game frames (card never leaves hand, elixir never drops -> 3 consecutive timeouts)
    states = [_state(ScreenName.IN_GAME, elixir=8, cards=hand, ready=[0, 1, 2, 3])] * 30
    dev = FakeDevice([0.01] * 30, clock)
    reader = FakeReader(states)
    rec = FakeRecorder()
    cfg = RunnerConfig(
        expected_package="nullsroyale.rel.free",
        fps=1.0,
        play_action_delay_s=2.0,
        max_consecutive_timeouts=3,
    )
    runner = MatchRunner(
        device=dev,
        state_reader=reader,
        policy=SimpleNamespace(choose=lambda s: Play(0, 3, 14)),
        profile=layout.MUMU_FULLSCREEN,
        recorder=rec,
        config=cfg,
        foreground_check=lambda: "nullsroyale.rel.free",
        clock=clock,
        clock_ns=clock_ns,
        sleep=sleep,
    )
    res = runner.run()
    assert res.stop_reason == "consecutive_play_timeouts"
    assert res.plays_submitted == 3
    assert res.plays_timed_out == 3
    # Verify NO timeout frame ever submitted a retry on the same frame!
    for ev in rec.events:
        if ev.get("play_event") and ev["play_event"]["kind"] == "timeout":
            assert ev["action"] is None
    assert dev.closed


def test_unknown_screen_15s_circuit_breaker():
    t = [0.0]
    clock = lambda: t[0]
    clock_ns = lambda: int(t[0] * 1e9)
    sleep = lambda dt: t.__setitem__(0, t[0] + dt)

    states = [_state(ScreenName.UNKNOWN)] * 25
    dev = FakeDevice([0.01] * 25, clock)
    reader = FakeReader(states)
    rec = FakeRecorder()
    cfg = RunnerConfig(
        expected_package="nullsroyale.rel.free",
        fps=1.0,
        max_unknown_seconds=15.0,
    )
    runner = MatchRunner(
        device=dev,
        state_reader=reader,
        policy=SimpleNamespace(choose=lambda s: None),
        profile=layout.MUMU_FULLSCREEN,
        recorder=rec,
        config=cfg,
        foreground_check=lambda: "nullsroyale.rel.free",
        clock=clock,
        clock_ns=clock_ns,
        sleep=sleep,
    )
    res = runner.run()
    assert res.stop_reason == "unknown_screen_timeout"
    assert dev.clicks == [] and dev.taps == []
    assert dev.closed


def test_match_runner_never_executes_shadow_and_rechecks_age(tmp_path):
    import json

    t = [20.0]
    hand = [Cards.SKELETONS, Cards.HOG_RIDER, Cards.CANNON, Cards.THE_LOG, Cards.ICE_SPIRIT]
    states = [_state(ScreenName.IN_GAME, cards=hand, ready=[0, 1])] * 2
    states += [_state(ScreenName.LOBBY)] * 3
    device = FakeDevice([.02] * 5, lambda: t[0])
    recorder = FakeRecorder()
    path = tmp_path / "shadow.jsonl"
    shadow = Shadow(Rules(SimpleNamespace(choose=lambda _: Play(1, 8, 9))), path)
    checks = [0]

    def focus():
        checks[0] += 1
        if checks[0] == 2:
            t[0] += .4  # a slow focus check invalidates the first action
        return "test"

    runner = MatchRunner(
        device=device, state_reader=FakeReader(states), recorder=recorder,
        policy=Rules(SimpleNamespace(choose=lambda _: Play(0, 3, 14))),
        shadow=shadow, profile=layout.MUMU_FULLSCREEN,
        config=RunnerConfig(expected_package="test", auto_start=False),
        foreground_check=focus, clock=lambda: t[0], clock_ns=lambda: int(t[0]*1e9),
        sleep=lambda dt: t.__setitem__(0, t[0]+dt),
    )
    result = runner.run()
    assert result.stale_frames_skipped == 1 and result.plays_submitted == 1
    assert len(device.taps) == 1
    assert device.taps[0][1] == layout.MUMU_FULLSCREEN.tile_to_device_xy(3, 14)
    proposals = [json.loads(line)["proposal"] for line in path.read_text().splitlines()]
    assert [p["hand_index"] for p in proposals] == [1, 1]
    assert recorder.events[2]["play_event"]["kind"] == "unresolved"
    assert shadow.closed and shadow.failed is None


def test_matchmaking_deadline_only_after_real_battle_click():
    import pytest
    from royale.runner import _StopRun
    for entered, stale, deadline in [(False, False, 30.), (True, False, 16.), (False, True, 16.)]:
        now = [0.]
        states = [_state(ScreenName.LOBBY, buttons=[_btn("battle")])]
        if entered:
            states.append(_state(ScreenName.IN_GAME))
        states += [_state(ScreenName.UNKNOWN)]*3
        dev = FakeDevice([1. if stale else .01], lambda: now[0])
        runner = MatchRunner(device=dev, state_reader=FakeReader(states),
                             policy=SimpleNamespace(choose=lambda s: None),
                             profile=layout.MUMU_FULLSCREEN, recorder=FakeRecorder(),
                             config=RunnerConfig(expected_package="pkg", stable_menu_frames=1),
                             foreground_check=lambda: "pkg", clock=lambda: now[0],
                             clock_ns=lambda: int(now[0]*1e9))
        runner.step()
        if entered:
            runner.step()
        for now[0] in (1., deadline-.01):
            runner.step()
        now[0] = deadline
        with pytest.raises(_StopRun, match="unknown_screen_timeout"):
            runner.step()
        assert len(dev.clicks) == int(not stale)
