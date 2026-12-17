"""Track the selected slot and actual spend independently of policy proposals."""
from dataclasses import dataclass

from clashroyalebuildabot.game.cards import Card


@dataclass
class PendingPlay:
    card: Card
    index: int
    tile_x: int
    tile_y: int
    started: float
    deadline: float
    preview: Card | None
    elixir: int
    meter: float | None
    missing: int = 0
    spend: float | None = None
    evidence: str = "waiting"
    form: str = "unknown"
    last_capture: float | None = None
    conflict: bool = False

    @classmethod
    def begin(cls, state, play, now, timeout):
        vision = getattr(state, "vision", None)
        preview = state.cards[0]
        if vision and vision.cards[0].confidence < .55:
            preview = None
        return cls(state.cards[play.hand_index+1], play.hand_index, play.tile_x, play.tile_y,
                   now, now + timeout, preview, state.elixir,
                   vision.elixir if vision and vision.elixir_confidence >= .5 else None,
                   form=vision.cards[play.hand_index+1].form if vision else "unknown",
                   last_capture=vision.captured_s if vision else None)

    def landed(self, state, now):
        elapsed = now - self.started
        if self.conflict or now > self.deadline or len(state.cards) != 5:
            return False
        vision = getattr(state, "vision", None)
        if vision:
            if self.last_capture is not None and vision.captured_s <= self.last_capture:
                return False
            self.last_capture = vision.captured_s
        slot = state.cards[self.index+1]
        if slot == self.card:
            self.missing = 0
            self.spend = None
            self.evidence = "waiting"
            return False
        refill = self.preview is not None and slot == self.preview
        if slot is not None and not refill:
            self.missing = 0
            self.spend = None
            self.evidence = "unexpected_replacement"
            # A clear contradictory identity, even before the minimum delay,
            # invalidates this receipt. Do not credit a later blank to it.
            self.conflict = not vision or vision.cards[self.index+1].confidence >= .75
            return False
        if elapsed < .12:
            return False
        self.missing += 1
        cost = self.card.cost
        if cost <= 0:
            return False
        observed = self.elixir - state.elixir
        if self.meter is not None and vision and vision.elixir_confidence >= .5:
            observed = self.meter - vision.elixir
        elif vision and vision.elixir_confidence < .5:
            observed = 0
        # Capture the spend before regeneration or a delayed replacement.
        if cost - .65 <= observed <= cost + .65:
            self.spend = round(observed, 3)
        elif observed > cost + .65:
            self.spend = None
            self.evidence = "excess_spend"
            return False
        if self.spend is None:
            self.evidence = "no_spend"
            return False
        if refill and (not vision or vision.cards[self.index+1].confidence >= .55):
            self.evidence = "preview_and_spend"
            return True
        if slot is None and self.missing >= 2 and elapsed >= .28:
            self.evidence = "slot_and_spend"
            return True
        self.evidence = "awaiting_refill"
        return False
