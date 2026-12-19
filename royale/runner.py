"""Safe M2 closed-loop match runner with strict focus, freshness, and circuit-breaker guards."""
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
import time

from clashroyalebuildabot.bot.plays import Play, check
from .confirmation import PendingPlay
from clashroyalebuildabot.constants.device_screen import HAND_CARD_BOXES
from clashroyalebuildabot.game import ScreenName, State

from . import lobby
from .policies import Observation, Receipt, Rules, Session
from .layout import LayoutProfile
from .device import _encode_png


@dataclass(frozen=True)
class RunnerConfig:
    expected_package: str
    max_games: int = 1
    max_seconds: float = 420.0
    fps: float = 5.0
    play_action_delay_s: float = 2.5
    max_action_frame_age_s: float = 0.35
    stable_menu_frames: int = 3
    menu_click_cooldown_s: float = 5.0
    max_consecutive_timeouts: int = 3
    max_unknown_seconds: float = 15.0
    tap_gap_s: float = 0.08
    auto_start: bool = True
    keep_native: bool = False
    matchmaking_seconds: float = 30.0


@dataclass
class RunResult:
    stop_reason: str
    games_completed: int
    frames: int
    actions_executed: int
    plays_submitted: int
    plays_confirmed: int
    plays_timed_out: int
    stale_frames_skipped: int
    elapsed_s: float


class _StopRun(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _card_centre(hand_index: int) -> tuple[float, float]:
    left, top, right, bottom = HAND_CARD_BOXES[hand_index]
    return (left + right) / 2.0, (top + bottom) / 2.0


def _find_button_xy(
    state: State, button_name: str, display_size: tuple[int, int]
) -> tuple[float, float] | None:
    best = None
    for btn in state.buttons:
        if btn.name == button_name:
            if best is None or btn.conf > best.conf:
                best = btn
    if best is None:
        return None
    return best.x * display_size[0], best.y * display_size[1]


class MatchRunner:
    """Closed-loop controller separating policy proposals from executed actions."""

    def __init__(
        self,
        *,
        device,
        state_reader,
        policy,
        profile: LayoutProfile,
        recorder,
        config: RunnerConfig,
        foreground_check: Callable[[], str | None],
        lobby_detector=None,
        shadow=None,
        clock: Callable[[], float] = time.monotonic,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if getattr(policy, "read_only", False):
            raise ValueError("Read-only policy cannot control the device")
        self.device = device
        self.state_reader = state_reader
        self.session = Session(policy if hasattr(policy, "observe") else Rules(policy))
        self.shadow = shadow
        self.profile = profile
        self.recorder = recorder
        self.config = config
        self.foreground_check = foreground_check
        self.lobby_detector = lobby_detector
        self.clock = clock
        self.clock_ns = clock_ns
        self.sleep = sleep

        self.games_completed = 0
        self.in_battle_seen = False
        self.pending_play: PendingPlay | None = None
        self.consecutive_timeouts = 0
        self.match_deadline = None
        self.unknown_since: float | None = None
        self.menu_streak_screen: ScreenName | None = None
        self.menu_streak_count = 0
        self.last_menu_click_at: float | None = None

        self.frames = 0
        self.actions_executed = 0
        self.plays_submitted = 0
        self.plays_confirmed = 0
        self.plays_timed_out = 0
        self.stale_frames_skipped = 0

    def _assert_foreground(self) -> None:
        active = self.foreground_check()
        if active != self.config.expected_package:
            raise _StopRun(f"foreground_changed:{active}")

    def _is_frame_fresh(self, received_ns: int) -> bool:
        age_s = (self.clock_ns() - received_ns) / 1e9
        return age_s <= self.config.max_action_frame_age_s

    def _update_menu_streak(self, screen: ScreenName) -> int:
        if screen in {ScreenName.LOBBY, ScreenName.END_OF_GAME, ScreenName.BYPASS_END_OF_GAME}:
            if screen == self.menu_streak_screen:
                self.menu_streak_count += 1
            else:
                self.menu_streak_screen = screen
                self.menu_streak_count = 1
            return self.menu_streak_count
        self.menu_streak_screen = None
        self.menu_streak_count = 0
        return 0

    def _click_menu_button(
        self, state: State, button_name: str, received_ns: int, now: float
    ) -> dict | None:
        if (
            self.last_menu_click_at is not None
            and now - self.last_menu_click_at < self.config.menu_click_cooldown_s
        ):
            return None
        xy = _find_button_xy(state, button_name, self.profile.display_size)
        if xy is None:
            return None
        if not self._is_frame_fresh(received_ns):
            self.stale_frames_skipped += 1
            return {"kind": "skipped_stale", "target": button_name}
        self._assert_foreground()
        if not self._is_frame_fresh(received_ns):
            self.stale_frames_skipped += 1
            return {"kind": "skipped_stale", "target": button_name}
        self.device.click(xy[0], xy[1])
        if button_name == "battle":
            self.match_deadline = now + self.config.matchmaking_seconds
        self.last_menu_click_at = now
        self.actions_executed += 1
        return {
            "kind": "click_button",
            "button": button_name,
            "xy": [round(xy[0], 1), round(xy[1], 1)],
        }

    def step(self) -> None:
        rgb = self.device.take_screenshot()
        if rgb is None:
            return
        native = getattr(self.device, "last_native_frame", None)
        received_ns = native.received_ns if native is not None else self.clock_ns()
        captured_s = (native.pts_us / 1e6) if native is not None else None

        t0 = self.clock_ns()
        timed_read = getattr(self.state_reader, "read_at", None)
        original = timed_read(rgb, captured_s) if timed_read else self.state_reader.run(rgb)
        state = lobby.review(rgb, original, self.lobby_detector)
        perception_ms = round((self.clock_ns() - t0) / 1e6, 2)
        now = self.clock()
        self.frames += 1

        proposal = None
        action = None
        play_event = None
        shadow_status = None
        battle = state is not None and state.screen == ScreenName.IN_GAME
        pixels = native.rgb_native if native is not None and battle else rgb
        obs = Observation(self.frames, state, captured_s, pixels)
        stop_after_record: str | None = None

        try:
            if not battle:
                interrupt = getattr(self.session.policy, "interrupt_pending", None)
                if interrupt:
                    interrupt()
            if state is None:
                return

            screen = state.screen
            streak = self._update_menu_streak(screen)

            if screen != ScreenName.IN_GAME:
                if self.pending_play is not None:
                    play_event = {"kind": "unresolved", "card": self.pending_play.card.name,
                                  "form": self.pending_play.form, "evidence": self.pending_play.evidence}
                    self.pending_play = None
                self.session.step(obs)

            if screen not in (ScreenName.LOBBY, ScreenName.UNKNOWN):
                self.match_deadline = None
            if screen == ScreenName.UNKNOWN:
                if self.unknown_since is None:
                    self.unknown_since = now
                deadline = self.match_deadline
                if deadline is None:
                    deadline = self.unknown_since + self.config.max_unknown_seconds
                if now >= deadline:
                    stop_after_record = "unknown_screen_timeout"
            else:
                self.unknown_since = None

            if screen == ScreenName.LOBBY:
                if self.in_battle_seen and streak >= self.config.stable_menu_frames:
                    self.games_completed += 1
                    self.in_battle_seen = False
                    if self.games_completed >= self.config.max_games:
                        stop_after_record = "completed_max_games"
                if (
                    stop_after_record is None
                    and (self.match_deadline is None or now >= self.match_deadline)
                    and self.config.auto_start
                    and self.games_completed < self.config.max_games
                    and streak >= self.config.stable_menu_frames
                ):
                    action = self._click_menu_button(state, "battle", received_ns, now)

            elif screen in {ScreenName.END_OF_GAME, ScreenName.BYPASS_END_OF_GAME}:
                if streak >= self.config.stable_menu_frames:
                    # Always tap OK to return cleanly to lobby (never auto-rematch).
                    action = self._click_menu_button(state, "ok", received_ns, now)

            elif screen == ScreenName.IN_GAME:
                self.in_battle_seen = True
                self.last_menu_click_at = None
                pending = self.pending_play
                timed_out_this_frame = False
                if self.pending_play is not None:
                    if self.pending_play.landed(state, now):
                        elapsed = round(now - self.pending_play.started, 3)
                        play_event = {
                            "kind": "confirmed",
                            "form": pending.form,
                            "evidence": pending.evidence,
                            "observed_spend": pending.spend,
                            "card": self.pending_play.card.name,
                            "elapsed_s": elapsed,
                        }
                        self.state_reader.record_play(
                            self.pending_play.card,
                            self.pending_play.tile_x,
                            self.pending_play.tile_y,
                            now,
                        )
                        self.plays_confirmed += 1
                        self.consecutive_timeouts = 0
                        self.pending_play = None
                    elif now >= self.pending_play.deadline:
                        elapsed = round(now - self.pending_play.started, 3)
                        play_event = {
                            "kind": "timeout",
                            "form": pending.form,
                            "evidence": pending.evidence,
                            "observed_spend": pending.spend,
                            "card": self.pending_play.card.name,
                            "elapsed_s": elapsed,
                        }
                        self.plays_timed_out += 1
                        self.consecutive_timeouts += 1
                        self.pending_play = None
                        timed_out_this_frame = True
                        if self.consecutive_timeouts >= self.config.max_consecutive_timeouts:
                            stop_after_record = "consecutive_play_timeouts"

                receipt = None
                if play_event:
                    receipt = Receipt(self.frames, Play(pending.index, pending.tile_x, pending.tile_y),
                                      play_event["kind"])
                # Feed every new observation, even during confirmation or timeout.
                can_decide = (stop_after_record is None and self.pending_play is None
                              and not timed_out_this_frame)
                proposal = self.session.step(obs, receipt, decide=can_decide)
                if self.shadow is not None:
                    shadow_status = self.shadow.submit(self.session.games, obs, receipt)
                if proposal and proposal["kind"] == "play":
                    play = Play(proposal["hand_index"], proposal["tile_x"], proposal["tile_y"])
                    card = check(state, play)
                    if not self._is_frame_fresh(received_ns):
                        self.stale_frames_skipped += 1
                        action = {"kind": "skipped_stale", "card": card.name}
                    else:
                        self._assert_foreground()
                        if not self._is_frame_fresh(received_ns):
                            self.stale_frames_skipped += 1
                            action = {"kind": "skipped_stale", "card": card.name}
                            return
                        card_xy = _card_centre(play.hand_index)
                        tile_xy = self.profile.tile_to_device_xy(
                            play.tile_x, play.tile_y
                        )
                        self.device.tap_sequence(
                            [card_xy, tile_xy], gap_s=self.config.tap_gap_s
                        )
                        self.actions_executed += 1
                        self.plays_submitted += 1
                        tap_now = self.clock()
                        self.pending_play = PendingPlay.begin(
                            state, play, tap_now, self.config.play_action_delay_s)
                        action = {
                            "kind": "play",
                            "card": card.name,
                            "form": self.pending_play.form,
                            "tap_completed_s": tap_now,
                            "hand_index": play.hand_index,
                            "tile_x": play.tile_x,
                            "tile_y": play.tile_y,
                            "card_xy": [round(card_xy[0], 1), round(card_xy[1], 1)],
                            "tile_xy": [round(tile_xy[0], 1), round(tile_xy[1], 1)],
                        }
        except _StopRun as exc:
            stop_after_record = exc.reason
        finally:
            native_png = None
            if self.config.keep_native and battle:
                if native is None or pixels.shape != (1280, 720, 3):
                    raise RuntimeError("Missing native battle frame")
                native_png = _encode_png(pixels)
            self.recorder.record(
                rgb,
                state,
                native_png=native_png,
                host_received_ns=received_ns,
                device_capture_s=captured_s,
                perception_ms=perception_ms,
                upstream_screen=original.screen.value if original else "error",
                lobby_review_applied=state is not original,
                proposal=proposal,
                shadow_status=shadow_status,
                action=action,
                play_event=play_event,
                games_completed=self.games_completed,
                stop_reason=stop_after_record,
            )

        if stop_after_record is not None:
            raise _StopRun(stop_after_record)

    def run(self) -> RunResult:
        started = self.clock()
        period = 1.0 / self.config.fps
        stop_reason = "completed"
        try:
            self._assert_foreground()
            while True:
                loop_start = self.clock()
                if loop_start - started >= self.config.max_seconds:
                    stop_reason = "max_seconds_reached"
                    break
                self.step()
                elapsed = self.clock() - loop_start
                if elapsed < period:
                    self.sleep(period - elapsed)
        except _StopRun as exc:
            stop_reason = exc.reason
        except KeyboardInterrupt:
            stop_reason = "keyboard_interrupt"
        finally:
            with ExitStack() as cleanup:
                if self.shadow is not None:
                    cleanup.callback(self.shadow.close)
                cleanup.callback(self.session.close)
                cleanup.callback(self.recorder.close)
                cleanup.callback(self.state_reader.close)
                cleanup.callback(self.device.close)

        return RunResult(
            stop_reason=stop_reason,
            games_completed=self.games_completed,
            frames=self.frames,
            actions_executed=self.actions_executed,
            plays_submitted=self.plays_submitted,
            plays_confirmed=self.plays_confirmed,
            plays_timed_out=self.plays_timed_out,
            stale_frames_skipped=self.stale_frames_skipped,
            elapsed_s=round(self.clock() - started, 2),
        )
