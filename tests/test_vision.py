"""M4 contract tests. No device, WSL, or saved recordings required."""
import json
import math
from pathlib import Path
import tomllib

import cv2
import numpy as np
import pytest
from clashroyalebuildabot import Cards
from clashroyalebuildabot.bot.plays import Play
from clashroyalebuildabot.detectors import elixir_reader as er
from clashroyalebuildabot.detectors.card_detector import art_embeddings
from clashroyalebuildabot.game import ScreenName, State
from clashroyalebuildabot.game.timer import Timer
from clashroyalebuildabot.game.towers import Towers

from royale.__main__ import load_deck
from royale.confirmation import PendingPlay
from royale.evaluation import restore
from royale.layout import MUMU_FULLSCREEN
from royale.policies import Observation, Session, make_policy
from royale.recorder import observation
from royale.state_adapter import CalibratedCardDetector, CalibratedTowerHPReader
from royale.vision import ElixirTracker, HandTracker, TowerState, Vision, bar_level
from royale.vision_eval import audit_identity, measure

BLANK = np.zeros((652, 368, 3), dtype=np.uint8)
HAND = [Cards.SKELETONS, Cards.MUSKETEER, Cards.CANNON, Cards.ICE_SPIRIT, Cards.FIREBALL]
ART = [("normal", .93)] * 5
CONFIG = tomllib.loads((Path(__file__).parents[1] / "clients.toml").read_text(encoding="utf8"))


def state(slot=Cards.MUSKETEER, elixir=7):
    cards = HAND.copy()
    cards[1] = slot
    return State([], [], elixir, Towers(), Timer(150, False), cards, list(range(4)),
                 ScreenName.IN_GAME)


def track(reader, now, card=Cards.MUSKETEER, evidence=ART):
    s = state(card)
    cards = reader.update(s, evidence, now)
    assert [i for i, c in enumerate(cards[1:]) if c.ready] == s.ready
    return s, cards


def test_deal_partial_hand_low_confidence_gap_and_new_form():
    h = HandTracker()
    for t in range(4):
        assert not track(h, t, None)[0].ready
    weak = ART.copy()
    weak[1] = ("unknown", .463)
    assert not track(h, 4, evidence=weak)[0].ready
    for now in (4.2, 4.4):
        assert not track(h, now)[0].ready
    assert track(h, 4.6)[0].ready == [0, 1, 2, 3]
    hero = ART.copy()
    hero[1] = ("hero", .9)
    s, cards = track(h, 4.8, evidence=hero)
    assert s.ready == [1, 2, 3] and cards[1].form == "hero"
    assert cards[1].base_id == "musketeer" and cards[1].stable_frames == 1
    assert not track(h, 6.1)[0].ready
    assert not track(h, 6.1)[0].ready
    assert not track(h, 6.2)[0].ready


@pytest.mark.parametrize("replacement,ready", [(Cards.SKELETONS, True), (Cards.HOG_RIDER, False)])
def test_preview_requires_prior_stability_and_real_vacancy(replacement, ready):
    h = HandTracker()
    for t in range(3):
        track(h, t)
    for t in (2.2, 2.4):
        assert track(h, t, None)[0].ready == [1, 2, 3]
    assert (0 in track(h, 2.6, replacement)[0].ready) == ready


@pytest.mark.parametrize("name", ["hog26", "logbait", "giant"])
def test_ordinary_presets_instantiate_detector_and_policy(name):
    assert CONFIG["deck"] == CONFIG["decks"]["hog26"]
    deck = CONFIG["decks"][name]
    assert len(art_embeddings()) == 183
    detector = CalibratedCardDetector(load_deck(dict(deck=deck)), MUMU_FULLSCREEN)
    assert set(detector.art_owners) == set(range(8))
    assert len(detector.run(BLANK)[0]) == 5
    policy = make_policy("crbab", deck)
    assert {c.name for c in policy.policy.cards_to_actions} == set(deck)
    if name != "hog26":
        with pytest.raises(ValueError, match="Hog"):
            make_policy("katacr", deck)


def test_evolution_and_normal_share_one_base_id():
    detector = CalibratedCardDetector(load_deck(CONFIG), MUMU_FULLSCREEN)
    owner = CONFIG["deck"].index("skeletons")
    normal, evolution = np.flatnonzero(detector.art_owners == owner)
    detector.similarity = np.eye(len(detector.art_vectors))
    assert detector.classify(normal, Cards.SKELETONS) == ("normal", 1.)
    assert detector.classify(evolution, Cards.SKELETONS) == ("evolution", 1.)
    assert detector.classify(normal, Cards.MUSKETEER) == ("unknown", 0.)


@pytest.fixture
def towers(monkeypatch):
    now = [0.]
    reader = CalibratedTowerHPReader(MUMU_FULLSCREEN, clock=lambda: now[0])
    def step(t, king=None, princess=4858, other=4858, enemy=16):
        now[0] = t
        hp = dict.fromkeys(reader._princess_names, other)
        hp.update(ally_king=king, enemy_king=enemy, left_ally_princess=princess)
        values = [hp[k] for k in reader._tower_boxes if getattr(reader.latest(), k).hp != 0]
        monkeypatch.setattr(reader._model, "read", lambda crops: values)
        result = reader.run(BLANK)
        for k, value in result.items():
            assert reader.evidence[k].hp == (value.hp if math.isfinite(value.hp) else None)
        return reader.evidence.copy()
    return step


def test_lower_tower_troops_do_not_set_king_hp(towers):
    towers(0, other=2184, enemy=None)
    seen = towers(.2, other=2184, enemy=None)
    assert seen["left_enemy_princess"].level == 7
    assert seen["enemy_king"] == TowerState(None, 0, "inactive", None, 0.)
    towers(.4, other=2184, enemy=5304)
    assert towers(.6, other=2184, enemy=5304)["enemy_king"] == TowerState(5304, 12, "ocr", 0, .8)
    towers(.8, other=2184, enemy=5170)
    assert towers(1., other=2184, enemy=5170)["enemy_king"].hp == 5170


def test_king_badge_requires_consecutive_frames_and_yields_to_hp(towers):
    towers(0, other=2184, enemy=7)
    assert towers(.2, other=2184, enemy=12)["enemy_king"].hp is None
    assert towers(2., other=2184, enemy=12)["enemy_king"].hp is None
    assert towers(2.2, other=2184, enemy=12)["enemy_king"] == TowerState(
        5304, 12, "inactive", None, .6)
    towers(2.4, other=2184, enemy=5832)
    assert towers(2.6, other=2184, enemy=5832)["enemy_king"] == TowerState(
        5832, 13, "ocr", 0, .8)


def test_colorless_king_drop_recovery_age_and_badges(towers):
    towers(0, 16)
    assert towers(.2, 16)["ally_king"].hp_source == "inactive"
    towers(.4, 7328)
    assert towers(.6, 7328)["ally_king"].hp == 7328
    assert towers(.8, 703)["ally_king"].hp == 7328
    assert towers(1., 703)["ally_king"].hp == 7328
    assert towers(1.2, 703)["ally_king"].hp == 703
    for t, value in [(1.4, 573), (1.8, 27), (2.2, 7)]:
        towers(t, value)
        assert towers(t+.2, value)["ally_king"] == TowerState(value, 16, "low_ocr", 0, .8)
    assert towers(2.6, 99999)["ally_king"].hp_age_ms == 200
    assert towers(3.5)["ally_king"] == TowerState(None, 16, "stale", 1100, 0)
    assert towers(3.7, 7)["ally_king"].hp == 7


def test_damage_burst_age_and_no_one_frame_outlier(towers):
    towers(0, 7000)
    towers(.2, 7000)
    towers(.4, 3)
    assert towers(.6, 7000)["ally_king"].hp == 7000
    towers(.8, 6900)
    hp = towers(1., 6800)["ally_king"]
    assert (hp.hp, hp.hp_age_ms, hp.hp_source) == (6900, 200, "cached")
    towers(1.2, 5000)
    towers(1.4, 4800)
    hp = towers(1.6, 4500)["ally_king"]
    assert (hp.hp, hp.hp_age_ms) == (5000, 400)


def test_princess_no_destroy_across_gap_or_global_blindness(towers):
    towers(0)
    towers(.2)
    towers(.4, princess=None)
    key = "left_ally_princess"
    for t in (4., 5., 6., 7.):
        assert towers(t, princess=None, other=None)[key].hp is None
    assert towers(7.1, princess=None)[key].hp is None
    assert towers(7.2, princess=4858)[key].hp == 4858
    for t in (8., 9., 10.):
        hp = towers(t, princess=None)[key]
    assert hp == TowerState(0, 16, "destroyed", 0, .9)
    assert towers(10.2)[key].hp == 0


def test_fractional_bar_and_clock_never_grant_integer():
    rgb = BLANK.copy()
    rgb[630:641, 101:152] = [200, 40, 200]
    rgb[630:641, 152:165] = [40, 80, 180]
    amount, visible = bar_level(rgb, 2)
    assert visible and amount == pytest.approx(2.52, abs=.03)
    meter = ElixirTracker()
    timer = Timer(40, True)
    assert meter.update(rgb, 2, True, timer, 0)[2] == "ocr_bar"
    assert meter.update(BLANK, 2, True, timer, .7)[0] == 2.99
    assert meter.update(BLANK, 2, True, timer, 2)[0] == 2
    assert meter.update(BLANK, 10, True, timer, 3)[0] == 10


def test_covered_meter_requires_contiguous_fill_and_preserves_spend():
    rgb = BLANK.copy()
    rgb[630:641, 101:330] = [225, 110, 225]
    rgb[630:637, 184:191] = 255  # text breaks the majority-pink scan
    assert er.elixir_from_bar(rgb) == 3
    vision = Vision()
    vision.snapshot(state(elixir=10), BLANK, 0, ART, {}, True)
    s = state(elixir=3)
    v = vision.snapshot(s, rgb, .2, ART, {}, False)
    assert s.elixir == 9 and 9 <= v.elixir < 10
    # A genuine six-unit spend leaves a dim tail, not another full cell.
    rgb[630:641, 177:330] = [40, 80, 180]
    rgb[630:641, 305:330] = [225, 110, 225]  # isolated pink cannot bridge a gap
    assert vision.meter.update(rgb, 3, False, s.timer, .4)[0] < 4


def test_bar_repair_cannot_override_ocr_or_bridge_capture_gap():
    rgb = BLANK.copy()
    rgb[630:641, 101:330] = [225, 110, 225]
    meter = ElixirTracker()
    timer = Timer(150, False)
    for now, ocr in ((.2, True), (2., False)):
        meter.reset()
        meter.update(rgb, 10, True, timer, 0.)
        assert meter.update(rgb, 3, ocr, timer, now)[0] < 4


def test_low_spend_flash_is_outside_full_notice():
    rgb = BLANK.copy()
    rgb[630:641, 101:152] = [225, 110, 225]
    rgb[630:637, 131:138] = 255
    timer = Timer(150, False)
    meter = ElixirTracker()
    meter.update(rgb, 2, True, timer, 0.)
    assert er.elixir_from_bar(rgb) == 1
    assert meter.update(rgb, 1, False, timer, .2)[0] < 2


def test_mumu_badge_and_covered_meter_if_available():
    root = Path(__file__).parents[1] / "runs" / "20261217T043001Z-142cdf7a" / "frames"
    if not root.exists():
        pytest.skip("Local M4 recording unavailable")

    def image(fid):
        return cv2.imread(str(root / f"{fid:06}.png"), cv2.IMREAD_COLOR_RGB)

    now = 0.
    reader = CalibratedTowerHPReader(MUMU_FULLSCREEN, clock=lambda: now)
    reader.run(image(62))
    now = .2
    seen = reader.run(image(63))
    assert seen.left_enemy_princess.level == seen.right_enemy_princess.level == 7
    assert (seen.enemy_king.level, seen.enemy_king.hp) == (12, 5304)
    timer = Timer(150, False)
    meter = ElixirTracker()
    previous = None
    for fid, expected in [(233, 9), (456, 8), (457, 8), (492, 9), (493, 9),
                          (501, 5), (741, 10), (790, 8), (888, 9), (902, 9)]:
        rgb = image(fid)
        raw = er.elixir_from_bar(rgb)
        assert raw < expected
        if previous != fid-1:
            meter.reset()
            meter.update(image(fid-1), 9 if fid == 501 else 10, True, timer, (fid-1)*.2)
        assert int(meter.update(rgb, raw, False, timer, fid*.2)[0]) == expected
        previous = fid


def test_game_state_json_roundtrip_and_policy_debounce():
    s = state()
    v = Vision()
    s.vision = v.snapshot(s, BLANK, 30., ART, {"ally_king": TowerState(None, 16, "stale", 1100, 0)}, True)
    restored = restore(json.loads(json.dumps(observation(s), allow_nan=False)))
    obs = Observation(1, restored, 30.)
    assert obs.game_state == s.vision
    assert not s.vision.hand_stable and not s.ready
    assert Session(make_policy("crbab", CONFIG["deck"])).step(obs) is None
    del s.vision
    assert not hasattr(restore(observation(s)), "vision")


def test_early_false_confirmation_and_conflicting_art():
    proof = PendingPlay.begin(state(), Play(0, 3, 14), 0., 2.5)
    assert not proof.landed(state(Cards.SKELETONS, 3), .063)
    assert not proof.landed(state(Cards.ICE_GOLEM, 3), .2)
    assert not proof.landed(state(None, 3), .4)
    assert not proof.landed(state(None, 3), .6)
    assert proof.evidence == "unexpected_replacement"


@pytest.mark.parametrize("cost", [0, 1, 3, 4, 5])
def test_spend_must_match_selected_slot_and_cost(cost):
    proof = PendingPlay.begin(state(), Play(0, 3, 14), 0., 2.5)
    assert not proof.landed(state(elixir=7-cost), .2)
    assert not proof.landed(state(None, 7-cost), .4)
    assert proof.landed(state(None, 7-cost), .6) == (cost == 4)
    assert not proof.landed(state(Cards.SKELETONS, 3), 2.6)


def test_duplicate_capture_cannot_confirm_and_audit_is_independent():
    v = Vision()
    group = []
    for i, card in enumerate([Cards.SKELETONS, Cards.MUSKETEER, None, None]):
        s = state(card, 7 if card else 3)
        s.vision = v.snapshot(s, BLANK, i*.2, ART if i else [("unknown", .463)]*5, {}, True)
        group.append(({}, s))
    assert audit_identity(group, 0, 0) == "musketeer"
    proof = PendingPlay.begin(group[1][1], Play(0, 3, 14), .2, 2.5)
    assert not proof.landed(group[2][1], .4)
    assert not proof.landed(group[2][1], .55)
    assert proof.landed(group[3][1], .6)


def test_eval_fails_on_incomplete_reference(monkeypatch, tmp_path):
    from royale import vision_eval
    (tmp_path/"manifest.json").write_text(json.dumps(dict(session_id=vision_eval.REFERENCE)))
    monkeypatch.setattr(vision_eval, "read_states", lambda *args: [])
    with pytest.raises(ValueError, match="annotations"):
        measure(tmp_path)


def test_reference_images_if_available():
    from royale.vision_eval import REFERENCE, TRUTH
    source = Path(__file__).parents[1] / "runs" / REFERENCE
    if not source.exists():
        pytest.skip("Local two-game regression recording unavailable")
    report = measure(source)
    counts = report["counts"]
    assert counts["submitted"] == counts["audit_correct"] == len(TRUTH) == 30
    assert 67 in report["blocked"] and not report["inconclusive"]
    assert counts["m4_correct"] == counts["m4_confirmed"] >= 23
    assert not report["princess_misses"]
    for fid, (expected, old, new) in report["hp_expected_old_new"].items():
        if fid != 270:
            assert new == expected
    assert report["elixir_approx_mae"]["m4"] < .1
