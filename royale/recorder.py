"""One directory per session. Preserve model inputs separately from overlays."""
import json
import math
import hashlib
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
from clashroyalebuildabot import ScreenName, Visualizer


def finite(value):
    return value if math.isfinite(value) else None


def observation(state):
    if state is None:
        return {"screen": "error"}
    out = {"screen": state.screen.value, "buttons": [asdict(b) for b in state.buttons]}
    if state.screen != ScreenName.IN_GAME:
        return out
    def units(detections):
        return [{"name": d.unit.name, **asdict(d.position)} for d in detections]
    cards = [card.name if card else None for card in state.cards]
    out.update(
        hand=cards[1:], next_card=cards[0] if cards else None, ready=state.ready,
        elixir=state.elixir, time_left=finite(state.timer.time_left),
        overtime=state.timer.overtime,
        towers={key: {"hp": finite(t.hp), "level": t.level or None}
                for key, t in state.towers.items()},
        allies=units(state.allies), enemies=units(state.enemies),
        opponent_cards=[c.name for c in state.opponent_cards],
    )
    if getattr(state, "vision", None) is not None:
        out["vision"] = asdict(state.vision)
    return out


def png(path, rgb):
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"Failed to encode {path}")
    path.write_bytes(data.tobytes())


class Recorder:
    def __init__(self, root: Path, metadata: dict, overlay_every: int = 5):
        now = datetime.now(timezone.utc)
        self.path = root / (now.strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:8])
        self.frames = self.path / "frames"
        self.frames.mkdir(parents=True)
        self.native = self.path / "native"
        self.keep_native = metadata.get("native_frames", False)
        self.battle_only = metadata.get("native_scope") == "in_game"
        if self.keep_native:
            self.native.mkdir()
        self.preview = self.path / "overlay"
        self.every = overlay_every
        self.count = 0
        self.last_screen = None
        self.last_digest = None
        self.repeats = 0
        self.screens = Counter()
        self.input_enabled = bool(metadata.get("input_enabled", False))
        self.visualizer = Visualizer(False, False, True, str(self.preview),
                                     str(self.frames), self._save_preview)
        (self.path / "manifest.json").write_text(json.dumps({
            **metadata, "session_id": self.path.name, "schema": 2, "vision_schema": 3,
            "started_utc": now.isoformat(), "input_enabled": self.input_enabled,
        }, indent=2, allow_nan=False), encoding="utf-8")
        self.log = (self.path / "events.jsonl").open("x", encoding="utf-8", buffering=1)

    def _save_preview(self, rgb):
        png(self.preview / f"{self.count:06}.png", rgb)

    def record(self, image, state, *, native_png=None, **details):
        required = self.keep_native and (not self.battle_only or
                                         (state is not None and state.screen == ScreenName.IN_GAME))
        if required != (native_png is not None):
            raise ValueError("Native frame availability differs from the session manifest")
        self.count += 1
        name = f"{self.count:06}.png"
        if native_png is not None:
            (self.native / name).write_bytes(native_png)
            details["native_image"] = f"native/{name}"
            details["native_sha256"] = hashlib.sha256(native_png).hexdigest()
        png(self.frames / name, image)
        obs = observation(state)
        digest = hashlib.blake2s(image.tobytes(), digest_size=12).hexdigest()
        duplicate = digest == self.last_digest
        self.last_digest = digest
        self.repeats += int(duplicate)
        self.screens[obs["screen"]] += 1
        event = {"frame_id": self.count, "image": f"frames/{name}",
                 "same_as_previous": duplicate, "state": obs, **details}
        self.log.write(json.dumps(event, allow_nan=False) + "\n")
        if state is not None and (obs["screen"] != self.last_screen or self.count % self.every == 0):
            self.visualizer.run(image, state)
        self.last_screen = obs["screen"]

    def close(self):
        self.log.close()
        (self.path / "summary.json").write_text(json.dumps({
            "frames": self.count, "same_as_previous": self.repeats,
            "screens": self.screens, "input_enabled": self.input_enabled,
        }, indent=2), encoding="utf-8")
