"""Causal visual observations. Times are seconds on one monotonic capture clock."""
from dataclasses import dataclass, replace
from typing import Literal
import math

import numpy as np
from .projectiles import Fireballs, Flight, Logs
from .tracking import EntityTracker, UnitState, OpponentState, OpponentTracker
from clashroyalebuildabot.detectors import elixir_reader as er


@dataclass(frozen=True)
class TowerState:
    hp: float | None
    level: int
    hp_source: str
    hp_age_ms: int | None
    hp_confidence: float


@dataclass(frozen=True)
class CardState:
    base_id: str | None
    form: Literal["normal", "evolution", "hero", "unknown"]
    cost: int | None
    ready: bool
    confidence: float
    stable_frames: int


@dataclass(frozen=True)
class GameState:
    captured_s: float
    towers: dict[str, TowerState]
    cards: tuple[CardState, ...]  # preview first
    units: tuple[UnitState, ...]
    hand_stable: bool
    elixir: float
    elixir_confidence: float
    elixir_source: str
    time_left: float | None
    overtime: bool
    opponent: OpponentState = OpponentState()
    flights: tuple[Flight, ...] = ()

    @classmethod
    def restore(cls, obj):
        return cls(**{**obj, "flights": tuple(Flight(**f) for f in obj.get("flights", ())),
                      "opponent": OpponentState.restore(obj.get("opponent", {})),
                      "towers": {k: TowerState(**v) for k, v in obj["towers"].items()},
                      "cards": tuple(CardState(**v) for v in obj["cards"]),
                      "units": tuple(UnitState(**v) for v in obj["units"])})


class HandTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = [None] * 5
        self.counts = [0] * 5
        self.started = False
        self.time = None
        self.expected = [None] * 5
        self.empty = [0] * 5

    def update(self, state, evidence, now):
        if self.time is not None and (now <= self.time or now - self.time > 1.1):
            self.reset()
        self.time = now
        preview = self.last[0] if self.counts[0] >= 2 else None
        cards = []
        ready = []
        for i, card in enumerate(state.cards):
            form, confidence = evidence[i]
            key = (card.name, form) if card and confidence >= .55 else None
            self.counts[i] = (self.counts[i] + 1 if key == self.last[i] else 1) if key else 0
            self.last[i] = key
            # A stable preview before a vacancy provides independent evidence
            # for a fast refill. Never use this shortcut during the deal.
            if i and card is None:
                if not self.empty[i]:
                    self.expected[i] = preview
                self.empty[i] += 1
            elif i:
                predicted = (self.started and self.empty[i] >= 2 and key is not None
                             and key == self.expected[i] and confidence >= .75)
                if i-1 in state.ready and (self.counts[i] >= 2 or predicted):
                    ready.append(i-1)
                self.empty[i] = 0
                self.expected[i] = None
            cards.append(CardState(card.name if card else None, form, card.cost if card else None,
                                   False, confidence, self.counts[i]))
        # Require three complete observations before the first decision.
        # Thereafter a refill only locks its own slot.
        if len(cards) == 5 and min(self.counts[1:]) >= 3 and len({c.base_id for c in cards[1:]}) == 4:
            self.started = True
        state.ready = ready if self.started else []
        for i in state.ready:
            cards[i+1] = replace(cards[i+1], ready=True)
        return tuple(cards)


def _fill_edge(integer):
    # MuMu at 368x652: fill spans approximately x=101..354.
    return 1 + round(integer * 25.4)


def _covered_bar(rgb, integer, previous):
    """Recover a broken pink run under the full-meter notice during a spend."""
    bar = er.crop(rgb, er.ELIXIR_BOX)
    r, g, b = np.moveaxis(bar.astype(np.int16), -1, 0)
    # White lettering interrupts the upstream majority-pink column scan.
    # Require pink throughout each intervening cell. A bright violet flash
    # can finish a mostly pink cell, but the dim recharge trail cannot.
    pink = ((r > 140) & (b > 150) & (r-g > 45) & (b-g > 35)).mean(axis=0) > .35
    flash = ((r > 95) & (g > 100) & (b > 195) & (b-r > 70)).mean(axis=0) > .35
    filled = pink | flash
    for i in range(integer, previous):
        cell = slice(_fill_edge(i), _fill_edge(i+1))
        if pink[cell].mean() < .55 or filled[cell].mean() < .85:
            break
        integer = i + 1
    return integer


def bar_level(rgb, integer):
    """Full segments are pink. The partial segment is a dim blue-purple trail."""
    bar = er.crop(rgb, er.ELIXIR_BOX)
    end = min(bar.shape[1], _fill_edge(integer + 1))
    start = _fill_edge(integer)
    if integer == 10:
        return 10., True
    segment = bar[:, start:end].astype(np.int16)
    r, g, b = np.moveaxis(segment, -1, 0)
    trail = ((r >= 26) & (r < 100) & (g > 63) & (g < 120) & (b > 130)
             & (b - r > 75)).mean(axis=0) >= .45
    pink = er._pink_columns(bar)
    visible = integer > 0 and pink[max(0, start-12):start].mean() > .25
    # Text covers the first segment. Avoid extrapolating from its pixels.
    if not visible or len(trail) < 20 or pink[start:end].mean() > .35:
        return float(integer), False
    indices = np.flatnonzero(trail)
    if len(indices) and (indices[0] > 5 or np.any(np.diff(indices) > 4)):
        return float(integer), False
    fraction = (indices[-1]+1) / len(trail) if len(indices) else 0.
    return float(integer + min(.99, fraction)), True


class ElixirTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = self.time = self.integer = None

    def update(self, rgb, integer, ocr, timer, now):
        dt = now - self.time if self.time is not None else 0
        # The centred notice starts after the third cell. A short run near
        # the number is often a real spend animation with residual colour.
        if not ocr and 0 < dt <= 1.1 and 3 <= integer < self.integer:
            integer = _covered_bar(rgb, integer, self.integer)
        bar, valid = bar_level(rgb, integer)
        # Standard 1v1. Predictions never grant a playable integer.
        mult = (3 if timer.overtime and timer.time_left <= 60 else
                2 if timer.overtime or timer.time_left <= 60 else 1)
        prediction = None
        if 0 < dt <= 1.1:
            value = self.last + dt * mult / 2.8
            if integer < self.integer:
                # Spending whole units preserves progress on the next segment.
                value -= self.integer - integer
            prediction = min(integer + .99, max(float(integer), value))
        if valid:
            estimate, confidence, source = bar, .9 if ocr else .65, "ocr_bar" if ocr else "bar"
            if prediction is not None and abs(prediction-bar) < .32:
                estimate = .65 * bar + .35 * prediction
            elif prediction is not None and abs(prediction-bar) > .5:
                confidence = .55
        else:
            estimate = prediction if prediction is not None else float(integer)
            confidence, source = (.55, "ocr_clock") if ocr else (.3, "bar_clock")
        self.time, self.integer = now, integer
        self.last = float(min(10, max(integer, min(integer+.99, estimate))))
        return round(self.last, 3), confidence, source


class Vision:
    def __init__(self):
        self.reset()

    def reset(self):
        self.entities = EntityTracker()
        self.fireballs = Fireballs()
        self.logs = Logs()
        self.opponent = OpponentTracker()
        self.hand = HandTracker()
        self.meter = ElixirTracker()

    def snapshot(self, state, rgb, now, evidence, towers, ocr):
        cards = self.hand.update(state, evidence, now)
        elixir, conf, source = self.meter.update(rgb, state.elixir, ocr, state.timer, now)
        # Live policy and offline replay must use the same visually backed integer.
        state.elixir = self.meter.integer
        units = self.entities.update(state, rgb, now)
        flights = self.fireballs.update(rgb, now) + self.logs.update(rgb, now)
        spells = (*getattr(state, "enemy_spells", ()), *(f.name for f in flights if f.enemy))
        enemy = self.opponent.update(now, state.timer, units, getattr(state, "opponent_cards", ()), spells)
        left = state.timer.time_left
        return GameState(now, dict(towers), cards, units, self.hand.started, elixir, conf, source,
                         left if math.isfinite(left) else None, state.timer.overtime, enemy, flights)
