"""Layout-calibrated thin wrapper around CRBAB 2.0 StateReader.

Never mutates vendor/crbab source files or upstream module globals.
"""
from collections.abc import Callable, Sequence
import dataclasses
import time

import numpy as np
from clashroyalebuildabot.constants.screenshot import ELIXIR_NUMBER_BOX, NEXT_CARD_BOX
from clashroyalebuildabot.detectors import (
    CardDetector,
    ElixirReader,
    ScreenDetector,
    StateReader,
    TimerReader,
    TowerHPReader,
    UnitDetector,
    elixir_reader,
    timer_reader,
)
from clashroyalebuildabot.detectors.opponent_deck import OpponentDeck
from clashroyalebuildabot.detectors.unit_tracker import UnitTracker
from clashroyalebuildabot.detectors.screen_detector import BATTLE_TIMER_CONFIDENCE
from clashroyalebuildabot.detectors.tower_hp_reader import (
    BAR_SHARE,
    RUBBLE_SECONDS,
    SIDES,
    bar_share,
    full_hp as upstream_full_hp,
)
from clashroyalebuildabot.game import game_data, ScreenName
from clashroyalebuildabot.game.cards import DECK_SIZE, Card
from clashroyalebuildabot.game.towers import UNKNOWN_HP, UNKNOWN_LEVEL, Tower, Towers
from clashroyalebuildabot.install import ensure_models
from clashroyalebuildabot.utils.error_handling import WikifiedError
from clashroyalebuildabot.utils.image import crop

from .layout import LayoutProfile, MUMU_FULLSCREEN, UPSTREAM_AVD
from .vision import TowerState, Vision
from .bars import raised_enemy_hud


class CalibratedScreenDetector(ScreenDetector):
    """ScreenDetector reading TIMER_BOX from a calibrated LayoutProfile."""

    def __init__(
        self,
        profile: LayoutProfile,
        *,
        fallback_timer_box: tuple[int, int, int, int] | None = None,
    ) -> None:
        super().__init__()
        self.profile = profile
        self.fallback_timer_box = fallback_timer_box

    def _read_timer(self, image: np.ndarray):
        boxes = [self.profile.timer_box]
        if self.fallback_timer_box and self.fallback_timer_box != self.profile.timer_box:
            boxes.append(self.fallback_timer_box)
        for box in boxes:
            ((text, confidence),) = self.timer.read_scored([crop(image, box)])
            parsed = timer_reader.parse(text)
            if parsed is not None and confidence >= BATTLE_TIMER_CONFIDENCE:
                return parsed
        return None

    def in_battle(self, image: np.ndarray) -> bool:
        self.last_timer = None
        self.last_elixir = None
        self.elixir_ocr = False
        timer = self._read_timer(image)
        if timer is None:
            return False
        (number,) = self.elixir.read([crop(image, ELIXIR_NUMBER_BOX)])
        if number is not None and number <= elixir_reader.MAX_ELIXIR:
            self.last_timer = timer
            self.last_elixir = number
            self.elixir_ocr = True
            return True
        if elixir_reader.bar_shows(image):
            self.last_timer = timer
            self.last_elixir = elixir_reader.elixir_from_bar(image)
            return True
        return False

    @staticmethod
    def _screen_from_buttons(buttons):
        # Ignore left-side false-positive close_x detections (e.g., opponent red/white
        # clan badges at x~0.22 on the end-of-game banner); real modal close_x sits on right.
        filtered = [
            b for b in buttons if not (b.name == "close_x" and b.x < 0.65)
        ]
        return ScreenDetector._screen_from_buttons(filtered)


class CalibratedTowerHPReader(TowerHPReader):
    """TowerHPReader using LayoutProfile boxes and local Level 16 cap handling.

    Does not mutate upstream game_data.TOWER_HITPOINTS and never guesses
    unobserved full King Tower HP for Level 16.
    """

    def __init__(
        self,
        profile: LayoutProfile,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.profile = profile
        self._tower_boxes = profile.tower_boxes
        self._princess_names = set(profile.princess_tower_boxes)
        super().__init__(clock=clock)

    def reset(self) -> None:
        super().reset()
        self._unseen_since = dict.fromkeys(self._princess_names)
        self._accepted = {}
        self._read_at = {}
        self._last_frame = None
        self._active = set()
        self._raised_enemy = False
        self._badge_candidates = {}
        self._king_levels = {}
        self.evidence = {}
        self._filters = {name: self._filters[name] for name in self._tower_boxes}

    def _hp_cap(self, name: str, level: int) -> float:
        kind = "king" if name.endswith("king") else "princess"
        if kind == "king":
            # Private servers or special tower troops can have a higher King level
            # than Princess level (e.g. Level 10 King with Level 4 tower troop).
            return max(upstream_full_hp(name, level), self.profile.king_hp_cap)
        if level != UNKNOWN_LEVEL:
            known = game_data.tower_hitpoints(kind, level)
            if known is not None:
                return known
            for hp, lvl in self.profile.extra_princess_hp_to_level.items():
                if lvl == level:
                    return float(hp)
            return self.profile.princess_hp_cap
        return max(upstream_full_hp(name, level), self.profile.princess_hp_cap)

    def _infer_level(self, hp: float) -> int | None:
        level = game_data.tower_level(hp)
        if level is not None:
            return level
        if hp != UNKNOWN_HP and int(hp) in self.profile.extra_princess_hp_to_level:
            return self.profile.extra_princess_hp_to_level[int(hp)]
        return None

    def _king_hp(self, level: int) -> int | None:
        return game_data.king_hitpoints(level) or self.profile.extra_king_hp_by_level.get(level)

    def _read_badge(self, name, tower, reading):
        """The idle MuMu crown has gold digits, unlike the white HP text."""
        level = reading if reading is not None and 1 <= reading <= 16 else None
        if reading is None and self.profile == MUMU_FULLSCREEN:
            y = 11 if name == "enemy_king" else 9
            badge = tower[y:y+8, 32:42]
            r, g, b = np.moveaxis(badge, -1, 0)
            if ((r > 180) & (g > 145) & (b < 120)).mean() >= .35:
                # Suppress the crown and place the glyphs on the HP model's baseline.
                digits = np.clip((g.astype(np.int16) - 110) * 3, 0, 255).astype(np.uint8)
                canvas = np.pad(digits, ((12, 0), (10, 0)))
                level, = self._model.read([np.repeat(canvas[..., None], 3, axis=2)])
        if level and self._king_hp(level) and self._badge_candidates.get(name) == level:
            self._king_levels[name] = level
        self._badge_candidates[name] = level

    def run(self, image: np.ndarray) -> Towers:
        now = self._clock()
        if self._last_frame is not None and not 0 < now - self._last_frame <= 1.1:
            # Elapsed time across a capture outage is not visual evidence.
            for tracker in self._filters.values():
                tracker.reset()
            self._badge_candidates.clear()
            self._unseen_since = dict.fromkeys(self._princess_names)
            if now < self._last_frame:
                self.reset()
        self._last_frame = now
        # Latch for the match so the surviving tower remains readable
        # after the other disappears. Never shift the arena or tap grid.
        if self.profile == MUMU_FULLSCREEN and not self._raised_enemy and raised_enemy_hud(image):
            self._raised_enemy = True

        def region(name, box):
            if self._raised_enemy and "enemy" in name:
                offset = 9 if name.endswith("king") else 15
                l, t, r, b = box
                return crop(image, (l, t-offset, r, b-offset))
            return crop(image, box)

        active = [
            (name, region(name, box))
            for name, box in self._tower_boxes.items()
            if not (
                name in self._unseen_since
                and getattr(self._towers, name).hp == 0
            )
        ]
        hps = self._model.read([tower for _, tower in active]) if active else []
        hud_visible = any(value is not None and 16 < value <= self.profile.king_hp_cap
                          for value in hps)
        changes = {}
        fresh = {}
        for (name, tower), hp in zip(active, hps, strict=True):
            last = getattr(self._towers, name)
            princess = name in self._unseen_since
            bar = bar_share(tower, "enemy" in name) >= BAR_SHARE
            if not princess and name not in self._active and name not in self._king_levels:
                self._read_badge(name, tower, hp)
            cap = self._hp_cap(name, last.level)
            valid = hp is not None and 0 < hp <= cap
            # An idle king's level badge is not a health reading. Once the
            # king is active, even a completely depleted colour track is valid.
            if valid and (princess or name in self._active or hp > 16):
                self._read_at[name, hp] = now
                # An inferred idle HP must not delay a higher real reading.
                baseline = UNKNOWN_HP if name not in self._active and hp > last.hp else last.hp
                filtered = self._filters[name].update(baseline, hp, now, cap)
                if filtered == UNKNOWN_HP:
                    filtered = last.hp
                changes[name] = Tower(hp=filtered, level=last.level)
                if filtered != UNKNOWN_HP and (filtered != last.hp or filtered == hp):
                    self._active.add(name)
                    if filtered == hp:
                        self._accepted[name] = now
                        fresh[name] = "ocr_bar" if bar else (
                            "low_ocr" if filtered < .35*cap else "ocr")
                    else:
                        # HPFilter may return a previous candidate during a burst.
                        self._accepted[name] = self._read_at[name, filtered]
                    self._first_hp.setdefault(name, filtered)
            else:
                self._filters[name].reset()
            if not princess:
                continue
            if valid or bar or not hud_visible:
                self._unseen_since[name] = None
                continue
            since = self._unseen_since[name]
            if since is None:
                self._unseen_since[name] = since = now
            # A blind frame alone is insufficient evidence of destruction.
            if now - since >= RUBBLE_SECONDS and name in self._active:
                changes[name] = Tower(hp=0, level=last.level)
                self._accepted[name] = now
        self._towers = self._with_levels(
            dataclasses.replace(self._towers, **changes)
        )
        public = {}
        for name, tower in self._towers.items():
            hp = tower.hp
            age = round(1000 * (now - self._accepted[name])) if name in self._accepted else None
            if hp == 0:
                source, confidence = "destroyed", .9
            elif name in fresh:
                source = fresh[name]
                confidence = .97 if source == "ocr_bar" else .8
            elif name.endswith("king") and name not in self._active:
                source, confidence = "inactive", .6 if hp != UNKNOWN_HP else 0.
            elif age is not None and age <= 1000:
                source, confidence = "cached", round(.7*(1-age/1200), 3)
            else:
                source, confidence = "stale", 0.
                public[name] = Tower(hp=UNKNOWN_HP, level=tower.level)
                hp = UNKNOWN_HP
            self.evidence[name] = TowerState(
                None if hp == UNKNOWN_HP else hp, tower.level, source, age, confidence)
        return dataclasses.replace(self._towers, **public)

    def _with_levels(self, towers: Towers) -> Towers:
        changes = {}
        for *princesses, king in SIDES:
            levels = {
                self._infer_level(self._first_hp.get(name, UNKNOWN_HP))
                for name in princesses
            }
            princess_level = levels.pop() if len(levels) == 1 else None
            if princess_level:
                for name in princesses:
                    tower = getattr(towers, name)
                    if tower.level == UNKNOWN_LEVEL:
                        changes[name] = Tower(hp=tower.hp, level=princess_level)

            # Tower troops can be underlevelled. Only the maximum level
            # establishes a King's level without independent King evidence.
            tower = getattr(towers, king)
            level = self._king_levels.get(king, tower.level)
            if not level and princess_level == 16:
                level = princess_level
            first = self._first_hp.get(king)
            if first is not None and first > (self._king_hp(level) or 0):
                level = next((n for n in range(1, 17) if self._king_hp(n) == first), UNKNOWN_LEVEL)
            full = self._king_hp(level)
            hp = tower.hp
            if full and king not in self._active and hp in (UNKNOWN_HP, self._king_hp(tower.level)):
                hp = full
            if level != tower.level or hp != tower.hp:
                changes[king] = Tower(hp=hp, level=level)
        return dataclasses.replace(towers, **changes)


class CalibratedCardDetector(CardDetector):
    """Align the preview crop for the upstream five-way card matcher."""

    def __init__(self, cards: Sequence[Card], profile: LayoutProfile) -> None:
        self.preview = profile.next_card_box
        super().__init__(cards)
        self.evidence = ()

    def embed(self, crops):
        vectors = super().embed(crops)
        self.similarity = vectors @ self.art_vectors.T
        return vectors

    def classify(self, row, card):
        if card is None:
            return "unknown", 0.
        owner = self.cards.index(card)
        scores = self.similarity[row]
        # The last vector is blank and has no card owner.
        own = scores[:-1][self.art_owners == owner]
        best = float(own.max())
        margin = best - max(float(scores[-1]), float(scores[:-1][self.art_owners != owner].max()))
        confidence = round(float(np.clip(min(best + .1, .52 + 2*margin), 0, 1)), 3)
        form = "evolution" if own.argmax() == 1 else "normal"
        return (form if confidence >= .55 else "unknown"), confidence

    def run(self, image: np.ndarray):
        aligned = image
        if self.preview != NEXT_CARD_BOX:
            aligned = image.copy()
            left, top, right, bottom = NEXT_CARD_BOX
            aligned[top:bottom, left:right] = crop(image, self.preview)
        cards, ready = super().run(aligned)
        self.evidence = tuple(self.classify(i, c) for i, c in enumerate(cards))
        return cards, ready


class CalibratedUnitDetector(UnitDetector):
    """UnitDetector reading an exact 352x480 crop from LayoutProfile."""

    def __init__(self, cards: Sequence[Card], profile: LayoutProfile) -> None:
        self._view_box = profile.unit_view_box
        super().__init__(cards)

    def view_box(self) -> tuple[int, int, int, int]:
        return self._view_box


class ReplayUnitTracker(UnitTracker):
    """Use frame PTS for accelerated replay, including recorded play receipts."""

    def __init__(self, units, clock):
        super().__init__(units)
        self.capture_clock = clock

    def update(self, *args, now, opponent):
        return super().update(*args, now=self.capture_clock(), opponent=opponent)


class CalibratedStateReader(StateReader):
    """CRBAB StateReader configured with a LayoutProfile (single model load)."""

    def __init__(
        self,
        cards: Sequence[Card],
        profile: LayoutProfile = MUMU_FULLSCREEN,
        *,
        allow_upstream_timer_fallback: bool = False,
        replay: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if len(cards) != DECK_SIZE:
            raise WikifiedError(
                "005",
                f"Your deck must have {DECK_SIZE} cards, "
                f"but {len(cards)} were given",
            )
        self.cards = cards
        self.profile = profile
        ensure_models()

        self.card_detector = CalibratedCardDetector(self.cards, profile)
        self.elixir_reader = ElixirReader()
        self.unit_detector = CalibratedUnitDetector(self.cards, profile)
        units = (unit for card in self.cards for unit in card.units)
        self.unit_tracker = (ReplayUnitTracker(units, lambda: self.timestamp)
                             if replay else UnitTracker(units))
        self.opponent_deck = OpponentDeck()
        fallback = UPSTREAM_AVD.timer_box if allow_upstream_timer_fallback else None
        self.screen_detector = CalibratedScreenDetector(
            profile, fallback_timer_box=fallback
        )
        self._clock = clock
        self.vision = Vision()
        self.tower_hp_reader = CalibratedTowerHPReader(profile, clock=lambda: self.timestamp)
        self.timer_reader = TimerReader()
        self._battle_memory = [
            self.tower_hp_reader,
            self.timer_reader,
            self.card_detector,
            self.unit_tracker,
            self.opponent_deck,
            self.vision,
        ]

    def read_at(self, image, captured_s):
        return self.run(image, captured_s=captured_s)

    def run(self, image, *, captured_s=None):
        self.timestamp = self._clock() if captured_s is None else captured_s
        state = super().run(image)
        if state is not None and state.screen == ScreenName.IN_GAME:
            state.vision = self.vision.snapshot(
                state, image, self.timestamp, self.card_detector.evidence,
                self.tower_hp_reader.evidence, self.screen_detector.elixir_ocr)
        return state
