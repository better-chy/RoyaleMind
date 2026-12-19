"""Isolated GPU worker, run by firstlight_adapter only. No device input."""

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "vendor/fl_deps"), str(ROOT / "vendor/firstlight"), str(ROOT)]
from royale.combat import TargetTracker, character_rules
from royale.deployments import LiveDeployments
# Some Windows torch wheels lack this vendored Python file. Local process only.
import importlib.util

torch_root = Path(importlib.util.find_spec("torch").origin).parent
if not (torch_root / "_vendor/packaging/version.py").exists():
    import packaging.version

    sys.modules.setdefault("torch._vendor.packaging.version", packaging.version)

import torch
from native_runner.arena import card_placement_mask, OccupiedFootprintV1, native_building_footprint
from native_runner.battle_env import TOWER_LAYOUT
from native_runner.contracts import (
    ActionMaskV1,
    CardKind,
    EntityStateV1,
    EpisodeConfigV1,
    ObservationV1,
    ObservationTier,
    PlayerStateV1,
    TimeStateV1,
    TowerStateV1,
)
from native_runner.training.card_features import LEVEL_11_MULTIPLIER_PERCENT
from native_runner.training.v4.factory import production_semantic_bundle, build_episode_tensorizer_v4
from native_runner.training.v4.policy_session import PolicySessionV4, load_policy_v4
from native_runner.training.v4.expert import FIRST_POLICY_DECISION_TICK, POLICY_DECISION_TICKS

RULES = hashlib.sha256(b"mumu-public-v1").hexdigest()
ALIASES = dict(
    furnace="Furnace_rework",
    rune_giant="GiantBuffer",
    ice_golem="IceGolemite",
    ice_spirit="IceSpirits",
    fire_spirit="FireSpirits",
    magic_archer="EliteArcher",
    royal_ghost="Ghost",
    night_witch="DarkWitch",
    dart_goblin="BlowdartGoblin",
    bandit="Assassin",
    cannon_cart="MovingCannon",
    sparky="ZapMachine",
    skeleton_barrel="SkeletonBalloon",
    royal_recruit="Recruit",
    zappy="MiniZapMachine",
    mother_witch="WitchMother",
    phoenix_large="Phoenix",
    elixir_golem_large="ElixirGolem1",
    elixir_golem_medium="ElixirGolem2",
    elixir_golem_small="ElixirGolem4",
    executioner="AxeMan",
    lumberjack="RageBarbarian",
    brawler="GoblinBrawler",
    phoenix_small="PhoenixNoRespawn",
    lava_pup="LavaPups",
    guard="SkeletonWarrior",
)


def key(name):
    return "".join(c for c in name.lower() if c.isalnum())


def card(name):
    cid = CARDS.get(name)
    return cid if cid in SPECS else None


class PublicView:
    """Tensorizer tracker interface backed only by GameState public estimates."""

    def reset(self, **kwargs):
        self.cycle = ()

    def end_episode(self):
        self.reset()

    def update(self, obs):
        self.cycle = obs.metadata["cycle"]
        self.estimate = obs.metadata["estimate"]

    def reconcile_owner_private_state(self, obs):
        pass

    def revealed_cards(self, owner):
        return ()  # enemy PlayerState supplies the complete public set

    def elixir_interval(self, owner):
        return max(0.0, self.estimate - 3), min(10.0, self.estimate + 3)

    def card_state(self, owner, card_id):
        distance = self.cycle.index(card_id) + 1 if owner and card_id in self.cycle else 0
        return SimpleNamespace(
            availability=2 if distance else 0, cycle_distance=distance, initial_state_known=False
        )

    def ability_state(self, *args, **kwargs):
        return SimpleNamespace(ready=False, cooldown_remaining_ms=None, remaining_charges=None)


@lru_cache(maxsize=512)
def placement(cid, lanes, buildings, form, bits):
    spec = SPECS[cid]
    mask = card_placement_mask(
        spec,
        0,
        ruleset_id=RULES,
        destroyed_enemy_princess_lanes=lanes,
        form="evolution" if form == 1 else "base",
        occupied_building_footprints=buildings,
    )
    rows = tuple(
        tuple(bool(bits & (1 << (y * 18 + x))) and ok for x, ok in enumerate(row))
        for y, row in enumerate(mask.rows)
    )
    return dict(
        row_major=rows,
        footprint_width_tiles=mask.footprint_width_tiles,
        footprint_height_tiles=mask.footprint_height_tiles,
        model_subcell_offset=mask.model_subcell_offset,
    )


class Episode:
    def __init__(self, match, deck, probe, sample=False, live=False):
        self.live = LiveDeployments() if live else None
        self.match = str(match)
        self.probe = probe
        ids = tuple(map(card, deck))
        if None in ids:
            raise ValueError(f"Unmapped cards: {[n for n in deck if card(n) is None]}")
        # Required structurally. Never expose these IDs to the actor or use
        # the native tracker, which assumes knowledge of both exact decks.
        self.config = EpisodeConfigV1(
            RULES, ids, ids, seed=0, decision_hz=4.0, event_driven_decisions=False
        )
        tensorizer = build_episode_tensorizer_v4(self.config, actor_owner=0)
        tensorizer.tracker = PublicView()
        self.session = PolicySessionV4(loaded.model, tensorizer, device="cuda", sample=sample)
        self.targets = TargetTracker()
        self.last = -1
        self.born = {}
        self.hp = {}

    def towers(self, game):
        towers, lanes = [], []
        for eid, owner, kind, x, y in TOWER_LAYOUT:
            side = "enemy" if owner else "ally"
            king = kind == "king"
            lane = kind.split("_")[-1]
            name = side + "_king" if king else f"{lane}_{side}_princess"
            reading = game["towers"][name]
            hp = reading["hp"]
            previous, full = self.hp.get(name, (None, None))
            if hp is None:
                hp = previous
            if hp is None:
                continue
            full = max(hp, full or 1.0)
            self.hp[name] = hp, full
            if not hp and owner and not king:
                lanes.append(lane)
            towers.append(
                TowerStateV1(
                    eid,
                    owner,
                    kind,
                    (x, y),
                    hp,
                    full,
                    tower_troop_id=None if king else 159000000,
                    active=hp > 0,
                    status=("activated",) if king and hp < full else (),
                )
            )
        return tuple(towers), tuple(lanes)

    def scene(self, game, tick, towers):
        entities, blocks, missing = [], [], []
        for u in game["units"]:
            name = u["name"]
            symbol = key(ALIASES.get(name, name))
            gid = CHARACTERS.get(symbol)
            x, y = u["x"], u["y"]
            if gid is None or u["entity_id"] is None or not (0 <= x < 18 and 0 <= y < 32):
                missing.append(name)
                continue
            cid = card(name) or SINGLE.get(symbol)
            spec = SPECS.get(cid)
            building = spec and spec.kind == CardKind.BUILDING
            pos = (x * 1000 + 500, y * 1000 + 500)
            if building and (fp := native_building_footprint(spec)):
                blocks.append(OccupiedFootprintV1(*pos, fp.width_tiles, fp.height_tiles, name))
            eid = u["entity_id"] + 100
            born = self.born.setdefault(eid, tick)
            ratio = u["hp_ratio"] if self.probe != "no_hp" else None
            _, full = UNIT_RULES.get(gid, (None, None))
            if not full:
                ratio = None
            entities.append(
                EntityStateV1(
                    eid,
                    int(u["enemy"]),
                    cid,
                    "building" if building else "troop",
                    pos,
                    native_data_global_id=gid,
                    age_ms=(tick - born) * 50,
                    hitpoints=full * ratio if ratio is not None else None,
                    max_hitpoints=full if ratio is not None else None,
                )
            )
        if self.probe not in ("targets", "no_targets"):
            entities = self.targets.update(tick, entities, towers, UNIT_RULES)
        if self.probe != "no_flights":
            for f in game.get("flights", ()):
                # FireballSpell and LogProjectileRolling in pinned projectiles.json.gz.
                gid = {"fireball": 10000000, "the_log": 10000032}.get(f["name"])
                if gid is None:
                    continue
                cid = card(f["name"])
                entities.append(EntityStateV1(
                    800000 + f["entity_id"], int(f["enemy"]), cid, "projectile",
                    (round(1000*(f["x"]+.5)), round(1000*(f["y"]+.5))),
                    native_data_global_id=gid,
                    # RGB evidence cannot claim simulator runtime provenance.
                ))
        if self.probe == "targets":
            # Deliberately noisy proximity heuristic, never a ground-truth target.
            for i, u in enumerate(entities):
                options = [
                    (sum((a - b) ** 2 for a, b in zip(u.position, v.position)), v.entity_id)
                    for v in entities
                    if v.owner != u.owner
                ]
                if options and min(options)[0] <= 5000**2:
                    entities[i] = replace(u, visible_target=min(options)[1])
        if self.probe == "projectile" and entities and tick % 20 == 0:
            # Synthetic stress input only. No claim of a real projectile detection.
            u = entities[0]
            entities.append(
                EntityStateV1(
                    900000 + tick,
                    1 - u.owner,
                    None,
                    "projectile",
                    u.position,
                    native_data_global_id=PROJECTILE,
                )
            )
        return tuple(entities), tuple(blocks), missing

    def observation(self, tick, game, masks):
        towers, lanes = self.towers(game)
        entities, blocks, missing = self.scene(game, tick, towers)
        slots, runtime, placements = {}, {}, {}
        for i, c in enumerate(game["cards"][1:]):
            cid = card(c["base_id"])
            if cid not in self.config.deck0 or str(cid) in slots or c["confidence"] < 0.55:
                continue
            slots[str(cid)] = i
            form = {"evolution": 1, "hero": 2}.get(c["form"], 0)
            runtime[str(i)] = dict(
                hand_slot=i,
                visible_card_id=cid,
                effective_card_id=cid,
                effective_cost=c["cost"],
                form_code=form,
            )
            if str(i) in masks and c["cost"] == SPECS[cid].elixir_cost:
                entry = placement(
                    cid,
                    lanes,
                    blocks if SPECS[cid].kind == CardKind.BUILDING else (),
                    form,
                    int(masks[str(i)], 16),
                )
                if any(map(any, entry["row_major"])):
                    placements[str(i)] = {**entry, **runtime[str(i)], "source_native_hand_slot": i}
        preview = game["cards"][0]
        own = PlayerStateV1(
            0,
            hand=tuple(map(int, slots)),
            deck=self.config.deck0,
            next_card=card(preview["base_id"]) if preview["confidence"] >= 0.55 else None,
            private_state_visible=True,
            elixir_exact=game["elixir"],
            crowns=len(lanes),
            metadata=dict(hand_slot_by_card=slots, hand_runtime_by_slot=runtime),
        )
        opp = game["opponent"]
        exposed = tuple(dict.fromkeys(filter(None, map(card, opp["exposed"]))))
        enemy = PlayerStateV1(
            1, revealed_cards=exposed, crowns=sum(not t.owner and not t.hitpoints for t in towers)
        )
        mask = ActionMaskV1(
            {"wait": True, "play_card": bool(placements)},
            tuple(str(i) in placements for i in range(4)),
            placements,
            reasons={"effective_elixir": game["elixir"]},
        )
        overtime = game["overtime"]
        left = game["time_left"]
        if left is None:
            left = max(0, (300 if overtime else 180) - tick / 20)
        mult = 3 if overtime and left <= 60 else 2 if overtime or left <= 60 else 1
        time = TimeStateV1(elapsed_ms=tick * 50, remaining_ms=round(left * 1000), elixir_multiplier=mult)
        return ObservationV1(
            ObservationTier.FAIR,
            tick,
            owner=0,
            episode_id=self.match,
            ruleset_id=RULES,
            time=time,
            phase="overtime" if overtime else "regulation",
            players=(own, enemy),
            towers=towers,
            entities=entities,
            action_mask=mask,
            metadata=dict(cycle=tuple(map(card, opp["cycle"])), estimate=opp["elixir"]),
        ), missing

    def step(self, tick, game, masks, receipt=None, allow_play=True):
        if tick <= self.last or tick % POLICY_DECISION_TICKS:
            raise ValueError("Nonmonotonic or off-grid tick")
        obs, missing = self.observation(tick, game, masks)
        if self.last < 0:
            self.session.start_episode(
                obs, initial_elixir={0: game["elixir"], 1: game["opponent"]["elixir"]}
            )
        self.last = tick
        if tick < FIRST_POLICY_DECISION_TICK:
            self.session.tensorizer.tensorize(obs, validate=False)
            return dict(actions=[], skipped="warmup")
        candidates = list(obs.action_mask.placement_masks)
        continuation, details = None, {}
        if self.live:
            continuation, details = self.live.process(
                self.session.tensorizer, game, obs.action_mask.placement_masks, receipt, allow_play
            )
            if continuation is not None:
                # Keep the observation clock moving while finishing the
                # preceding turn. Do not sample a competing deployment.
                locked = replace(obs.action_mask, kinds={"wait": True, "play_card": False},
                                 hand_slots=(False,) * 4, placement_masks={})
                obs = replace(obs, action_mask=locked)
        result = self.session.decide(obs)
        actions = [
            [a.hand_slot, *a.target_grid] for a in result.decoded.actions if a.kind.value == "play_card"
        ]
        if self.live:
            if continuation is not None:
                if actions:
                    raise ValueError("V4 returned an action while locked")
                actions = [continuation]
            else:
                self.live.stage(self.session.tensorizer, tick, game, actions)
        return dict(
            **details,
            actions=actions,
            candidates=candidates,
            targets=sum(u.visible_target is not None for u in obs.entities),
            projectiles=sum(u.entity_kind == "projectile" for u in obs.entities),
            hp_observed=sum(u.hitpoints is not None for u in obs.entities),
            forward_ms=result.inference_ms,
            unmapped=missing,
            allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )


def send(seq, **payload):
    print(json.dumps(dict(v=1, id=seq, **payload), allow_nan=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    loaded = load_policy_v4(sys.argv[1], device="cuda")
    bundle = production_semantic_bundle()
    SPECS = bundle.card_specs
    CHARACTERS = {key(name): gid for gid, name in bundle.entity_archetype_catalog.character_global_ids}
    UNIT_RULES = character_rules(ROOT / "vendor/firstlight", bundle.entity_archetype_catalog.character_global_ids,
                                 LEVEL_11_MULTIPLIER_PERCENT)
    SINGLE = {
        key(s.summoned_forms[0]): cid
        for cid, s in SPECS.items()
        if len(s.summoned_forms) == 1 and s.kind == CardKind.TROOP and s.count == 1
    }
    PROJECTILE = next(
        int(k.split(":")[1])
        for k in bundle.entity_archetype_catalog.archetype_keys
        if k.startswith("projectile:")
    )
    send(
        0,
        sha256=loaded.checkpoint_sha256,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        checkpoint=loaded.checkpoint_id,
    )
    warmed = False
    episode = None
    for line in sys.stdin:
        msg = json.loads(line)
        op, seq, match = msg["op"], msg["id"], str(msg["match"])
        if op == "start":
            CARDS = msg["card_ids"]
            sampling = msg.get("sample", False)
            episode = Episode(match, msg["deck"], msg["probe"], sampling, msg.get("live", False))
            startup = {}
            if not warmed:
                # Capture the CUDA graph before attaching a live shadow. The throwaway
                # session cannot seed the real LSTM, public memory or previous action.
                warm = Episode("warmup", msg["deck"], "base", sampling)
                sample = dict(
                    towers={
                        n: {"hp": None}
                        for n in (
                            "ally_king",
                            "enemy_king",
                            "left_ally_princess",
                            "right_ally_princess",
                            "left_enemy_princess",
                            "right_enemy_princess",
                        )
                    },
                    cards=[dict(base_id=None, confidence=0)] * 5,
                    units=[],
                    elixir=5.0,
                    opponent=dict(exposed=[], cycle=[], elixir=5.0),
                    overtime=False,
                    time_left=176,
                )
                cold = warm.step(FIRST_POLICY_DECISION_TICK, sample, {})["forward_ms"]
                warm.session.end_episode()
                del warm
                warmed = True
                startup["cold_ms"] = cold
            if sampling:
                torch.manual_seed(msg["seed"])
            send(seq, **startup)
        elif episode is None or match != episode.match:
            raise ValueError("Wrong episode")
        elif op == "end":
            episode.session.end_episode()
            episode = None
            send(seq)
        elif op == "step":
            send(seq, match=match, tick=msg["tick"], **episode.step(
                msg["tick"], msg["game"], msg["masks"], msg.get("receipt"), msg.get("allow_play", True)
            ))
        else:
            raise ValueError(op)
