"""2.6 Hog / StARformer adapter. No Android, application control or network access."""
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from .worker import Worker

from clashroyalebuildabot.bot.plays import Play, hand_card, tiles_for

from .policies import Decision
from .bars import extract_bars

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/katacr"
FEATURE_VERSION = "rgb-bar2-tower-centers-v3"
# Modal sprite centres in golem_ai replays (top-down). These cells only
# describe model observations. Placement and clicks use the game grid.
TOWER_CELLS = {
    "left_enemy_princess": (3, 5), "right_enemy_princess": (14, 5),
    "left_ally_princess": (3, 24), "right_ally_princess": (14, 24),
    "enemy_king": (9, 1), "ally_king": (9, 28),
}
MODEL = "StARformer_3L_v0.8_golem_ai_cnn_blocks__nbc128__ep30__step50__0__20240512_181646"
# CardClassification epoch 010 metadata. Input cards use these IDs,
# but select actions use one-based hand slots.
CARD_IDS = {name: i for i, name in enumerate((
    "cannon", "empty", "fireball", "hog_rider", "ice_golem", "ice_spirit",
    "ice_spirit_evolution", "musketeer", "skeletons", "skeletons_evolution", "the_log",
))}
DECK = set(CARD_IDS) - {"empty", "ice_spirit_evolution", "skeletons_evolution"}
ALIASES = {"minipekka": "mini-pekka", "elixir_golem_large": "elixir-golem-big",
           "elixir_golem_medium": "elixir-golem-mid"}


def verify_weights():
    base = VENDOR / "logs/Policy"
    lines = (base / "StARformer_3L__step50.sha256").read_text(encoding="utf-8-sig").splitlines()
    paths = {}
    for line in lines:
        digest, path = line.split(None, 1)
        rel = path.replace(chr(92), "/").split("/Policy/")[-1]
        paths[rel] = digest.lower()
    signature = hashlib.sha256(json.dumps(paths, sort_keys=True).encode()).hexdigest()
    if len(paths) != 28 or signature != "ea2b66bf0928166b1fde386448c82e8e9ca28c395ef03b5d4787a1a03db8b5d4":
        raise ValueError("KataCR checkpoint manifest differs from pinned epoch 003")
    for rel, expected in paths.items():
        with (base / rel).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint mismatch: {rel}")
    return signature


def unit_ids():
    path = VENDOR / "katacr/constants/label_list.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    labels = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "id", None) == "unit_list")
    if len(labels) != 155 or hashlib.sha256(json.dumps(labels).encode()).hexdigest() != "21efa858e5ecea5f945f69e9cc3640af60b2c0fe88a33fc8253fdcb45cdbbd4e":
        raise ValueError("KataCR label version mismatch")
    return {name: i for i, name in enumerate(labels)}


class Bridge(Worker):
    """One WSL worker per model, including across consecutive games."""

    def __init__(self):
        self.fingerprint = verify_weights()
        command = ["wsl.exe", "-d", "Ubuntu-26.04", "--exec",
                 "/home/xiaoming/envs/katacr/bin/python", "-I", "-B", "-u",
                 "royale/kata_worker.py", MODEL]
        super().__init__(command, ROOT, "KataCR")


def decode(action, elixir):
    if len(action) != 4 or any(type(v) is not int for v in action):
        raise ValueError("Expected four integer outputs")
    slot, x, y, delay = action
    if not (1 <= slot <= 4 and 0 <= x < 18 and 0 <= y < 32 and 0 <= delay <= 20):
        raise ValueError("KataCR action out of range")
    # As in eval.py and InteractEnv, delay is a gate, never a scheduled tap.
    if delay > 8 and elixir != 10:
        return None
    return Play(slot - 1, x, 31 - y)


def adjust_tile(play, state, reply):
    """Constrained decoding of the same card. Never cross the river or move a spell."""
    if play is None:
        return play, {}
    card = hand_card(state, play.hand_index)
    if not card or play.hand_index not in state.ready or state.elixir < card.cost:
        return play, {}
    x, y = play.tile_x, play.tile_y
    legal = {tuple(tile) for tile in tiles_for(card, state)}
    if (x, y) in legal:
        return play, {}
    info = {"original_tile": [x, y], "correction": "abstain"}
    if card.target_anywhere or card.name == "the_log":
        return None, info
    # Score only immediate cardinal neighbours. No diagonal or distant clamping.
    options = [(u, v) for u, v in ((x-1,y), (x+1,y), (x,y-1), (x,y+1))
               if (u, v) in legal and (v < 16) == (y < 16)]
    if not options or "x_logits" not in reply:
        return None, info
    u, v = max(options, key=lambda t: reply["x_logits"][t[0]] + reply["y_logits"][31-t[1]])
    info["correction"] = "neighbor"
    return Play(play.hand_index, u, v), info


class Features:
    def __init__(self, labels):
        self.labels = labels
        self.hp = {}
        self.rtg = 3.0
        self.seconds = 0
        self.full_since = None

    def encode(self, obs, previous):
        s = obs.state
        if len(s.cards) != 5:
            raise ValueError("Expected preview and four slots")
        cards = [CARD_IDS[c.name if c else "empty"] for c in s.cards]
        if math.isfinite(s.timer.time_left):
            elapsed = (300 if s.timer.overtime else 180) - int(s.timer.time_left)
            self.seconds = min(299, max(self.seconds, elapsed))
        units, missing = [], Counter()
        reward = 0.0
        for name, tower in s.towers.items():
            enemy = int("enemy" in name)
            king = name.endswith("king")
            if math.isfinite(tower.hp):
                old, full = self.hp.get(name, (tower.hp, tower.hp))
                if old > tower.hp and full > 0:
                    delta = (old - tower.hp) / full
                    if tower.hp == 0:
                        delta += 3 if king else 1
                    reward += delta if enemy else -delta
                self.hp[name] = tower.hp, max(full, tower.hp)
            if tower.hp != 0:
                units.append([self.labels["king-tower" if king else "queen-tower"],
                              enemy, *TOWER_CELLS[name]])
        for side, detections in enumerate((s.allies, s.enemies)):
            for d in detections:
                name = d.unit.name
                cls = self.labels.get(ALIASES.get(name, name.replace("_", "-")), -1)
                x, y = d.position.tile_x, d.position.tile_y
                if cls == -1:
                    missing[name] += 1
                if not (0 <= x < 18 and 0 <= y < 32):
                    missing["out_of_bounds"] += 1
                    continue
                units.append([cls, side, x, 31-y])
        if s.elixir == 10 and obs.capture_s is not None:
            if self.full_since is None:
                self.full_since = obs.capture_s
            elif obs.capture_s - self.full_since >= 1:
                reward -= .05
                self.full_since = obs.capture_s
        else:
            self.full_since = None
        self.rtg = max(1.0, self.rtg - reward)
        action = ({"card_id": 0, "xy": None} if previous is None else
                  {"card_id": previous.hand_index + 1,
                   "xy": [previous.tile_x, 31 - previous.tile_y]})
        return dict(cards=cards, units=units, elixir=s.elixir if s.elixir is not None else -1,
                    previous=action, time=self.seconds, rtg=self.rtg), dict(missing)


class KataPolicy:
    def __init__(self, deck, bridge=None, *, bars=True, center_shift=0, fixed_rtg=False,
                 correct_tiles=True, align=True):
        if len(deck) != 8 or set(deck) != DECK:
            raise ValueError("This checkpoint requires ordinary Hog 2.6")
        self.labels = unit_ids()
        self.bridge = bridge or Bridge()
        self.match = None
        self.bars = bars
        self.center_shift = center_shift
        self.fixed_rtg = fixed_rtg
        self.correct_tiles = correct_tiles
        self.align = align

    def start(self, match):
        self.features = Features(self.labels)
        self.previous = None
        self.decision = None
        self.bridge.call("start", match=match)
        self.match = match

    def feedback(self, receipt):
        if receipt.status == "confirmed":
            self.previous = receipt.play

    def observe(self, obs):
        data, missing = self.features.encode(obs, self.previous)
        counts = {"towers": 0, "units": 0}
        if self.bars and obs.rgb is not None:
            data["bars"], counts = extract_bars(obs.rgb, obs.state, align=self.align)
        if self.fixed_rtg:
            data["rtg"] = 3.0
        if self.center_shift:
            for unit in data["units"]:
                if unit[0] not in (0, 1):
                    unit[3] = max(0, min(31, unit[3] - self.center_shift))
        self.previous = None
        reply = self.bridge.call("step", match=self.match, frame=obs.frame, obs=data)
        if reply["match"] != self.match or reply["frame"] != obs.frame:
            raise RuntimeError("Stale KataCR observation")
        raw = reply["action"]
        play = decode(raw, data["elixir"])
        if reply.get("bar_count", 0) != sum(counts.values()):
            raise RuntimeError("Health strip count mismatch")
        change = {}
        if self.correct_tiles:
            play, change = adjust_tile(play, obs.state, reply)
        self.decision = Decision(play, dict(raw=raw, missing=missing, history=reply["history"],
                                            bars=counts, **change,
                                            forward_ms=reply["forward_ms"]))

    def decide(self):
        if self.decision is None:
            raise RuntimeError("No observation yet")
        return self.decision

    def end(self, reason):
        if self.match is not None:
            match, self.match = self.match, None
            self.bridge.call("end", match=match)

    def close(self):
        self.bridge.close()
