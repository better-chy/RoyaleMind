from dataclasses import dataclass, asdict
from types import SimpleNamespace

import numpy as np
import pytest

from royale.combat import TargetTracker
from royale.m5_probe import full_wait
from royale.projectiles import Fireballs, Logs
from royale.vision import GameState


@dataclass(frozen=True)
class Actor:
    entity_id: int
    owner: int
    position: tuple
    native_data_global_id: int
    entity_kind: str = "troop"
    visible_target: int | None = None


def test_targets_require_stable_unique_and_legal_opponent():
    rules = {1: ({"Range": 3000, "AttacksGround": True}, 250),
             2: ({"FlyingHeight": 2000}, 60), 3: ({}, 100)}
    attacker = Actor(101, 0, (2000, 3000), 1)
    air = Actor(102, 1, (3000, 3000), 2)
    ground = Actor(103, 1, (4000, 3000), 3)
    tracker = TargetTracker()
    pair = [attacker, air, ground]
    assert tracker.update(5, pair, (), rules)[0].visible_target is None
    assert tracker.update(10, pair, (), rules)[0].visible_target == 103
    tower = SimpleNamespace(owner=1, entity_id=4, position=(5000, 3000), hitpoints=100)
    assert tracker.update(15, pair, [tower], rules)[0].visible_target is None
    rules[1][0]["TargetOnlyBuildings"] = True
    assert tracker.update(20, pair, [tower], rules)[0].visible_target is None
    assert tracker.update(25, pair, [tower], rules)[0].visible_target == 4
    assert tracker.update(40, pair, [tower], rules)[0].visible_target is None
    tower.hitpoints = 0
    assert tracker.update(45, pair, [tower], rules)[0].visible_target is None


@pytest.mark.parametrize("enemy", [False, True])
def test_fireball_requires_motion_origin_trail_and_current_pixels(enemy):
    def frame(y, flame=True):
        rgb = np.zeros((652, 368, 3), np.uint8)
        rgb[y-6:y+6, 178:190] = (255, 221, 49)
        tail = y-22 if enemy else y+9
        if flame:
            rgb[tail:tail+12, 178:190] = (251, 121, 40)
        return rgb

    track = Fireballs()
    start, step = (112, 40) if enemy else (405, -40)
    assert not track.update(frame(start), 1)
    assert not track.update(frame(start), 1.2)
    seen = track.update(frame(start+step), 1.4)
    assert len(seen) == 1 and seen[0].enemy == enemy
    assert track.update(frame(start+2*step), 1.6)[0].entity_id == seen[0].entity_id
    assert not track.update(frame(start+3*step, False), 1.8)
    assert not track.update(frame(start), 3)
    game = GameState(1.4, {}, (), (), True, 5, .9, "bar", 160, False, flights=seen)
    data = asdict(game)
    assert GameState.restore(data) == game
    del data["flights"]
    assert not GameState.restore(data).flights


def test_log_requires_persistent_motion_and_studs():
    def frame(y, studs=True):
        rgb = np.zeros((652, 368, 3), np.uint8)
        rgb[y:y+6, 100:153] = (210, 133, 84)
        rgb[y+6:y+12, 100:153] = (96, 70, 50)
        if studs:
            rgb[y-3:y+4, 108:113] = (146, 163, 196)
        return rgb

    tracker = Logs()
    assert not tracker.update(frame(200), 0)
    assert not tracker.update(frame(214), .2)
    shot, = tracker.update(frame(228), .4)
    assert shot.enemy and shot.name == "the_log"
    assert tracker.update(frame(242), .6)[0].entity_id == shot.entity_id
    assert not tracker.update(frame(256, False), .8)
    assert not tracker.update(frame(270), 1.)
    assert not tracker.update(frame(270), 1.2)
    assert not tracker.update(frame(270), 1.4)


def test_hp_label_matching_needs_both_axes():
    from royale.hp_eval import same_bar
    assert same_bar((45, 30, 65, 37), (44, 31, 64, 36))
    assert not same_bar((45, 30, 65, 37), (44, 44, 64, 49))
    assert not same_bar((45, 30, 65, 37), (61, 31, 81, 36))


def test_full_wait_does_not_count_illegal_or_unobserved_intervals():
    def step(t, candidates=True):
        return dict(pts=t, candidates=["1"] if candidates else [], kind="wait", elixir=10)
    assert full_wait([step(0), step(.25), step(.5, False), step(.75), step(5), step(5.4)]) == .4
