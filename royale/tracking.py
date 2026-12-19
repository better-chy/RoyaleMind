"""Public observations only. Identities and cycle estimates are local to one game."""

from dataclasses import dataclass, replace
from math import hypot

from clashroyalebuildabot import Cards
from clashroyalebuildabot.detectors.opponent_deck import CARDS_OF

from .bars import unit_health


@dataclass(frozen=True)
class UnitState:
    name: str
    enemy: bool
    x: int
    y: int
    confidence: float
    entity_id: int | None = None
    hp_ratio: float | None = None
    hp_confidence: float = 0.0
    hp_source: str = "unknown"
    hp_age_ms: int | None = None


class EntityTracker:
    def __init__(self, measure=None):
        self.measure = measure
        self.tracks = {}
        self.next_id = 1
        self.anchors = {}
        self._source = {}
        self._uses_source = False

    def update(self, state, rgb, now, *, source_ids=None):
        """Optional upstream IDs are local to one battle. Never mix two assignment modes."""
        rows = [
            UnitState(d.unit.name, bool(side), d.position.tile_x, d.position.tile_y, float(d.position.conf))
            for side, group in enumerate((state.allies, state.enemies))
            for d in group
        ]
        self.tracks = {k: v for k, v in self.tracks.items() if 0 < now - v[0] <= 0.85}
        if source_ids is not None:
            if len(rows) != len(source_ids) or len(set(source_ids)) != len(rows) or None in source_ids:
                raise ValueError("Expected one distinct upstream ID per detection")
        if self._uses_source != (source_ids is not None):
            self.tracks.clear()
            self.anchors.clear()
            self._uses_source = source_ids is not None
        pairs = []
        self._source = {k: v for k, v in self._source.items() if k in self.tracks}
        for i, row in enumerate(rows):
            for key, (seen, old) in self.tracks.items():
                if row.enemy != old.enemy:
                    continue
                if source_ids is None:
                    eligible = row.name == old.name
                else:
                    eligible = self._source.get(key) == source_ids[i]
                if eligible:
                    distance = hypot(row.x - old.x, row.y - old.y)
                    if distance <= 1.5 + 4 * (now - seen):
                        pairs.append((distance + now - seen, i, key))
        used = set()
        for _, i, key in sorted(pairs):
            if key in used or rows[i].entity_id is not None:
                continue
            used.add(key)
            seen, old = self.tracks[key]
            if old.name != rows[i].name:
                # A class change can also be a transformation. Keep identity only.
                rows[i] = replace(rows[i], entity_id=key)
                self.anchors.pop(key, None)
                continue
            confidence = old.hp_confidence * 0.5 ** ((now - seen) / 0.35)
            rows[i] = replace(
                rows[i],
                entity_id=key,
                hp_ratio=old.hp_ratio if confidence >= 0.2 else None,
                hp_confidence=round(confidence, 3) if confidence >= 0.2 else 0.0,
                hp_source="cache" if confidence >= 0.2 else "unknown",
                hp_age_ms=(old.hp_age_ms or 0) + round(1000*(now-seen)) if confidence >= 0.2 else None,
            )
        previous = {
            i: self.anchors[row.entity_id] for i, row in enumerate(rows)
            if row.entity_id in self.anchors and now - self.tracks[row.entity_id][0] <= .35
        }
        anchors = {}
        measure = self.measure or unit_health
        health = measure(rgb, state, previous=previous, anchors=anchors)
        self.anchors = {}
        for i, row in enumerate(rows):
            if row.entity_id is None:
                row = replace(row, entity_id=self.next_id)
                self.next_id += 1
            if i in health:
                ratio, confidence = health[i]
                row = replace(row, hp_ratio=ratio, hp_confidence=confidence, hp_source="rgb", hp_age_ms=0)
            if i in anchors:
                self.anchors[row.entity_id] = anchors[i]
            rows[i] = row
            self.tracks[row.entity_id] = now, row
        if source_ids is not None:
            current = set(source_ids)
            self._source = {k: v for k, v in self._source.items() if v not in current}
            self._source.update((row.entity_id, sid) for row, sid in zip(rows, source_ids))
        return tuple(rows)


@dataclass(frozen=True)
class OpponentState:
    exposed: tuple[str, ...] = ()
    cycle: tuple[str, ...] = ()  # last four inferred spends, oldest first
    elixir: float = 5.0
    confidence: float = 0.0
    plays: int = 0

    @property
    def possible_hand(self):
        return tuple(c for c in self.exposed if c not in self.cycle)

    @classmethod
    def restore(cls, data):
        return cls(
            **{**data, "exposed": tuple(data.get("exposed", ())), "cycle": tuple(data.get("cycle", ()))}
        )


# Ignore ambiguous children (e.g. skeletons) and indirect spawns.
DIRECT = {
    unit.name: cards[0] for unit, cards in CARDS_OF.items() if len(cards) == 1 and cards[0].units[0] == unit
}


class OpponentTracker:
    def __init__(self):
        self.time = None
        self.value = 5.0
        self.hits = {}
        self.last = {}
        self.cycle = []
        self.pool = []
        self.plays = 0

    def update(self, now, timer, units, known=(), spells=()):
        if self.time is not None and now < self.time:
            self.__init__()
        if self.time == now:
            return self.snapshot
        dt = now - self.time if self.time is not None else 0.0
        mult = (
            3
            if timer.overtime and timer.time_left <= 60
            else 2
            if timer.overtime or timer.time_left <= 60
            else 1
        )
        self.time = now
        self.value = min(10.0, self.value + dt * mult / 2.8)
        for card in known:
            if card.name not in self.pool and len(self.pool) < 8:
                self.pool.append(card.name)
        # Optional public spell sightings are base card names. Never infer from damage.
        candidates = [Cards.by_name(name) for name in spells]
        for u in units:
            if not u.enemy or u.entity_id is None or u.confidence < 0.5 or u.name not in DIRECT:
                continue
            hits = self.hits.get(u.entity_id, 0) + 1
            self.hits[u.entity_id] = hits
            if hits == 3 and (u.y >= 15 or DIRECT[u.name].target_anywhere):
                candidates.append(DIRECT[u.name])
        for card in candidates:
            name = card.name
            if now - self.last.get(name, -100.0) < 5:
                continue
            if name not in self.pool:
                if len(self.pool) >= 8:
                    continue
                self.pool.append(name)
            self.last[name] = now
            self.plays += 1
            self.value = max(0.0, self.value - card.cost)
            self.cycle = [c for c in self.cycle if c != name][-3:] + [name]
        self.snapshot = OpponentState(
            tuple(self.pool),
            tuple(self.cycle),
            round(self.value, 3),
            0.25 if self.plays and dt <= 1.1 else 0.1,
            self.plays,
        )
        return self.snapshot
