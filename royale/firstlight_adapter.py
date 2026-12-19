"""Device-free FirstLight policy. Only the worker imports PyTorch or native_runner."""

from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play, affordable_hand, tiles_for

from .policies import Decision
from .worker import Worker

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/firstlight"
COMMIT = "4c82496ad5af49a3c7ea2392f26ff7bac33d9707"
MODELS = {
    "general": (
        "General/checkpoint-step-00000460.pt",
        "2fb7a94fa5df0f12bd72433874487bc7d84a4efb2a6dac827d7adff0a5eef083",
    ),
    "active_il": (
        "active IL/checkpoint-step-00000030.pt",
        "769ead4de0bb77a799ebb28d0baa44b221e9b2620a83cc6b4bc96a011b777594",
    ),
}


def verify_weights(variant):
    name, digest = MODELS[variant]
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=VENDOR, text=True).strip() != COMMIT:
        raise ValueError("FirstLight checkout differs from pinned commit")
    base = VENDOR / "checkpoints"
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf8"))
    entry = next(m for m in manifest["models"] if m["path"] == name)
    path = base / name
    with path.open("rb") as f:
        if (
            entry["bytes"] != path.stat().st_size
            or entry["sha256"] != digest
            or hashlib.file_digest(f, "sha256").hexdigest() != digest
        ):
            raise ValueError(f"FirstLight checkpoint mismatch: {name}")
    return path, digest


class Bridge(Worker):
    def __init__(self, variant):
        path, self.fingerprint = verify_weights(variant)
        python = os.environ.get("FIRSTLIGHT_PYTHON", "D:/ruanjian/miniconda3/envs/xiangmuke/python.exe")
        super().__init__(
            [python, "-I", "-B", "-u", "royale/firstlight_worker.py", str(path)],
            ROOT,
            "FirstLight",
            timeout=30,
        )
        if self.info["sha256"] != self.fingerprint:
            self.close()
            raise ValueError("FirstLight loaded a different checkpoint")


class DecisionClock:
    """Sample once per 250 ms PTS bucket. Never fill gaps with a future frame."""

    def __init__(self):
        self.origin = None
        self.last = -1

    def sample(self, game):
        if self.origin is None:
            duration = 300 if game.overtime else 180
            elapsed = max(0.0, duration - game.time_left) if game.time_left is not None else 0.0
            self.origin = game.captured_s - elapsed
        tick = 5 * math.floor((game.captured_s - self.origin) * 4 + 1e-6)
        if tick <= self.last or tick >= 6000:
            return None
        self.last = tick
        return tick


def encode(obs):
    game = obs.game_state
    if game is None:
        raise ValueError("FirstLight needs M4 vision. Re-read legacy frames with royale.m5_frames")
    # Bit sets are row-major, y=0 at home. The worker also applies the native mask.
    masks = {}
    if not obs.allow_play:
        return dict(game=asdict(game), masks=masks)
    for i, card in affordable_hand(obs.state):
        slot = game.cards[i + 1]
        if (
            not game.hand_stable
            or not slot.ready
            or slot.base_id != card.name
            or slot.form == "unknown"
            or card.name == "mirror"
            or game.elixir < card.cost
        ):
            continue
        masks[str(i)] = hex(sum(1 << (18 * y + x) for x, y in set(map(tuple, tiles_for(card, obs.state)))))
    return dict(game=asdict(game), masks=masks)


class FirstLightPolicy:
    read_only = True

    def __init__(self, deck, variant="general", bridge=None, *, probe="base", read_only=True, sample=False, seed=42):
        if len(set(deck)) != 8 or len(deck) != 8 or variant not in MODELS:
            raise ValueError("Expected eight unique cards and a supported FirstLight checkpoint")
        self.deck = list(deck)
        self.variant = variant
        self.probe = probe
        self.sample = sample
        self.seed = seed
        self.read_only = bool(read_only)
        self.bridge = bridge or Bridge(variant)
        self.match = None
        if bridge is None:
            try:
                self.start("preflight")
                self.end("preflight")
            except BaseException:
                self.bridge.close()
                raise

    def start(self, match):
        self.end("reset")
        self.clock = DecisionClock()
        self.decision = None
        self.receipt = None
        self.interrupted = False
        start = self.bridge.call(
            "start",
            match=str(match),
            deck=self.deck,
            probe=self.probe,
            live=not self.read_only,
            sample=self.sample, seed=self.seed,
            card_ids={c.name: c.id_ for c in Cards.all()},
        )
        if "cold_ms" in start:
            self.bridge.info["cold_ms"] = start["cold_ms"]
        self.match = str(match)

    def observe(self, obs):
        game = obs.game_state
        if game is None:
            raise ValueError("FirstLight requires GameState")
        tick = self.clock.sample(game)
        if tick is None:
            self.decision = Decision(details={"skipped": "clock"})
            return
        packet = encode(obs)
        if not self.read_only:
            packet.update(receipt=self.receipt, allow_play=obs.allow_play and not self.interrupted)
            if self.interrupted:
                packet["masks"] = {}
            self.interrupted = False
        reply = self.bridge.call("step", match=self.match, tick=tick, **packet)
        self.receipt = None
        if (reply.pop("match"), reply.pop("tick")) != (self.match, tick):
            raise RuntimeError("Stale FirstLight reply")
        actions = reply.pop("actions")
        play = None
        for slot, x, y in actions:
            if (
                not all(type(i) is int for i in (slot, x, y))
                or not 0 <= slot < 4
                or not 0 <= x < 18
                or not 0 <= y < 32
            ):
                raise ValueError("Invalid FirstLight action")
        if actions:
            play = Play(*actions[0])
        self.decision = Decision(play, dict(tick=tick, actions=actions, variant=self.variant, **reply))

    def decide(self):
        if self.decision is None:
            raise RuntimeError("No observation yet")
        return self.decision

    def interrupt_pending(self):
        # A confirmed first card can be buffered between ticks when
        # the screen disappears. Keep its receipt, cancel the remainder.
        if self.match is not None and not self.read_only:
            self.interrupted = True

    def feedback(self, receipt):
        # A receipt can arrive between two 250 ms decision ticks.
        # Shadow and replay observe other actors and must ignore their taps.
        if not self.read_only:
            if self.receipt is not None:
                raise RuntimeError("Duplicate FirstLight receipt")
            play = receipt.play
            self.receipt = dict(status=receipt.status, action=[play.hand_index, play.tile_x, play.tile_y])

    def end(self, reason):
        if self.match is not None:
            match, self.match = self.match, None
            self.bridge.call("end", match=match)

    def close(self):
        self.bridge.close()
