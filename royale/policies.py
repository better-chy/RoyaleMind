"""Device-independent policies, a shared legality check and episode boundaries."""
from dataclasses import asdict, dataclass, field, replace
from typing import Protocol
import time

import numpy as np
from clashroyalebuildabot.actions import actions_for_deck
from clashroyalebuildabot.bot.plays import Play, PlayRejected, check, hand_card
from clashroyalebuildabot.bot.policy import ScoringPolicy
from clashroyalebuildabot.game import ScreenName, State


@dataclass(frozen=True)
class Observation:
    frame: int
    state: State
    capture_s: float | None
    rgb: np.ndarray | None = field(default=None, repr=False, compare=False)
    allow_play: bool = True

    @property
    def game_state(self):
        return getattr(self.state, "vision", None)


@dataclass(frozen=True)
class Receipt:
    frame: int
    play: Play
    status: str


@dataclass(frozen=True)
class Decision:
    play: Play | None = None
    details: dict = field(default_factory=dict)


class Policy(Protocol):
    def start(self, match: str) -> None: ...
    def observe(self, obs: Observation) -> None: ...
    def decide(self) -> Decision: ...
    def feedback(self, receipt: Receipt) -> None: ...
    def end(self, reason: str) -> None: ...
    def close(self) -> None: ...


class Rules:
    """Adapter for upstream choose(state) policies, including existing M2 clients."""

    def __init__(self, policy):
        self.policy = policy

    def start(self, match):
        self.state = None

    def observe(self, obs):
        self.state = obs.state

    def decide(self):
        return Decision(self.policy.choose(self.state))

    def feedback(self, receipt):
        pass

    def end(self, reason):
        self.state = None

    def close(self):
        pass


def make_policy(name, deck, variant="general", *, allow_experimental=False, sample=False, seed=42) -> Policy:
    if name in ("crbab", "scoring"):
        return Rules(ScoringPolicy(actions_for_deck(deck)))
    if name == "firstlight":
        from .firstlight_adapter import FirstLightPolicy
        return FirstLightPolicy(deck, variant, read_only=not allow_experimental, sample=sample, seed=seed)
    if name == "katacr":
        from .kata_adapter import KataPolicy
        return KataPolicy(deck)
    raise ValueError(f"Unsupported policy {name}")


def review(state, decision):
    """Log attempted plays even when rejected. No substitution or coordinate clipping."""
    play = decision.play
    if play is None:
        return {"kind": "wait", **decision.details}
    card = hand_card(state, play.hand_index)
    item = {**decision.details, **asdict(play), "card": card.name if card else None,
            "affordable": bool(card and state.elixir >= card.cost)}
    try:
        check(state, play)
    except PlayRejected as exc:
        return dict(item, kind="rejected", reason=exc.reason.value)
    return dict(item, kind="play")


class Session:
    """One policy instance per stream. A transient unknown screen isn't a new game."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.active = False
        self.games = 0
        self.last_frame = -1

    def start(self, match):
        self.end("reset")
        self.policy.start(str(match))
        self.active = True
        self.games += 1
        self.last_frame = -1

    def end(self, reason):
        if self.active:
            self.active = False
            self.policy.end(reason)

    def step(self, obs, receipt=None, *, decide=True):
        state = obs.state
        if state is None:
            return None
        if state.screen != ScreenName.IN_GAME:
            if state.screen in (ScreenName.LOBBY, ScreenName.END_OF_GAME,
                                 ScreenName.BYPASS_END_OF_GAME):
                self.end(state.screen.value)
            return None
        if not self.active:
            self.start(self.games + 1)
        if obs.frame <= self.last_frame:
            raise ValueError("Duplicate or out-of-order observation")
        self.last_frame = obs.frame
        t0 = time.perf_counter_ns()
        if receipt is not None:
            self.policy.feedback(receipt)
        # A recurrent policy must see the frame during confirmation, but
        # it must not record a second deployment while input is blocked.
        self.policy.observe(obs if decide else replace(obs, allow_play=False))
        if not decide or (obs.game_state is not None and not obs.game_state.hand_stable):
            return None
        item = review(state, self.policy.decide())
        item["policy_ms"] = round((time.perf_counter_ns() - t0) / 1e6, 3)
        return item

    def close(self):
        try:
            self.end("closed")
        finally:
            self.policy.close()
