"""Deterministic combat estimates from visible geometry and pinned unit rules."""
from dataclasses import replace
import gzip
import json
from math import hypot


def character_rules(root, characters, multipliers):
    with gzip.open(root / "native_runner/data/competitive/card_logic.json.gz") as f:
        nodes = json.load(f)["nodes"]
    result = {}
    for gid, name in characters:
        node = nodes.get("CHARACTER."+name) or nodes.get("BUILDING."+name)
        if not node:
            continue
        record = node["effective_record"]
        multiplier = multipliers.get(record.get("Rarity"))
        hp = record.get("Hitpoints")
        # Tournament-equivalent scale for the actor, never a claim about
        # the level of an undetected opponent.
        maximum = hp * multiplier // 100 if hp and multiplier else None
        result[gid] = (record, maximum)
    return result


class TargetTracker:
    """Infer only sustained, unambiguous engagements. IDs are local to a match."""

    def __init__(self):
        self.previous = {}
        self.tick = None

    def update(self, tick, units, towers, rules):
        previous = self.previous if self.tick is not None and 0 < tick-self.tick <= 10 else {}
        self.tick = tick
        self.previous = {}
        out = []
        for u in units:
            record, _ = rules.get(u.native_data_global_id, ({}, None))
            reach = record.get("Range") or 0
            options = []
            if reach:
                for v in (*units, *towers):
                    if v.owner == u.owner:
                        continue
                    tower = not hasattr(v, "entity_kind")
                    if tower and not v.hitpoints:
                        continue
                    if record.get("TargetOnlyBuildings") and not tower and v.entity_kind != "building":
                        continue
                    other = {} if tower else rules.get(v.native_data_global_id, (None, None))[0]
                    if other is None:
                        continue
                    if not record.get("AttacksAir" if other.get("FlyingHeight") else "AttacksGround"):
                        continue
                    distance = hypot(v.position[0]-u.position[0], v.position[1]-u.position[1])
                    radius = 1500 if tower else other.get("CollisionRadius", 0)
                    if (record.get("MinimumRange") or 0) <= distance <= reach + radius + record.get("CollisionRadius", 0):
                        options.append(v.entity_id)
            if len(options) == 1:
                evidence = (u.position, options[0])
                self.previous[u.entity_id] = evidence
                if previous.get(u.entity_id) == evidence:
                    u = replace(u, visible_target=options[0])
            out.append(u)
        return out
