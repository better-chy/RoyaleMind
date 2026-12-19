"""Compare shadow proposals at shared decision times, no device or taps."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import random
import tomllib

from clashroyalebuildabot.bot.plays import Play, hand_card, tiles_for, affordable_hand
from loguru import logger

from .evaluation import restore, percentile
from .firstlight_adapter import FirstLightPolicy, DecisionClock, COMMIT
from .m5_frames import ROOT, GAMES, HOLDOUT, deck, native
from .policies import Observation, Receipt, Session, make_policy

POLICIES = ("crbab", "katacr", "general", "active_il", "no_hp", "targets", "projectile")
OUTPUT = ROOT / "m5_probe"
FRAMES = ROOT / "m5_frames"
EXPERIMENTS = ("general_sample", "active_il_sample", "no_targets", "no_flights")
EXTENDED = ("general", "active_il", "general_sample", "active_il_sample", "katacr")


def run(name):
    random.seed(42)
    configured = deck(GAMES[0])
    if name in ("crbab", "katacr"):
        policy = make_policy(name, configured)
    else:
        policy = FirstLightPolicy(
            configured,
            "active_il" if name.startswith("active_il") else "general",
            sample=name.endswith("_sample"),
            probe=name if name in (*POLICIES[4:], "no_targets", "no_flights") else "base",
        )
    path = OUTPUT / (name + ".jsonl")
    tmp = path.with_suffix(".tmp")
    with closing(Session(policy)) as session, tmp.open("w") as out:
        for game in GAMES:
            if deck(game) != configured:
                raise ValueError(game)
            session.start(game)
            clock = DecisionClock()
            lines = (FRAMES / (game + ".jsonl")).read_text().splitlines()
            for line in lines:
                row = json.loads(line)
                fid = row["frame_id"]
                state = restore(row["state"])
                tick = clock.sample(state.vision)
                score = tick is not None and tick >= 90 and state.vision.hand_stable
                pixels = native(game, row) if name == "katacr" else None
                receipt = Receipt(fid, Play(*row["confirmed"]), "confirmed") if row["confirmed"] else None
                obs = Observation(fid, state, row["device_capture_s"], pixels)
                item = session.step(obs, receipt, decide=score)
                if not score:
                    continue
                if not item or item.get("skipped") or item.get("tick", tick) != tick:
                    raise ValueError(f"Clock disagreement {game}/{fid}")
                item["elixir"] = state.vision.elixir
                item["pts"] = row["device_capture_s"]
                if "candidates" in item:
                    item["candidate_cards"] = [hand_card(state, int(i)).name for i in item["candidates"]]
                if item["kind"] != "wait":
                    c = hand_card(state, item["hand_index"])
                    item["tile_ok"] = bool(c and [item["tile_x"], item["tile_y"]] in tiles_for(c, state))
                out.write(
                    json.dumps(dict(game=game, frame=fid, tick=tick, item=item), allow_nan=False) + "\n"
                )
            session.end("recording_end")
            out.flush()
            print(name, game, "done", flush=True)
        info = dict(getattr(getattr(policy, "bridge", None), "info", {}))
        if isinstance(policy, FirstLightPolicy):
            info.update(variant=policy.variant, sample=policy.sample, seed=policy.seed)
        (OUTPUT / (name + ".json")).write_text(json.dumps(info, indent=2))
    tmp.replace(path)


def full_wait(items):
    """Longest uninterrupted full-elixir wait with a legal candidate."""
    start = previous = None
    longest = 0.
    for item in items:
        now = item.get("pts")
        if now is None or item.get("elixir") != 10 or not item.get("candidates") or item["kind"] != "wait":
            start = previous = None
            continue
        if start is None or now <= previous or now-previous > .55:
            start = now
        longest = max(longest, now-start)
        previous = now
    return round(longest, 3)


def stats(items):
    attempts = [i for i in items if i["kind"] != "wait"]
    legal = [i for i in attempts if i["kind"] == "play"]
    cards = Counter(i["card"] for i in legal)
    tiles = Counter((i["tile_x"], i["tile_y"]) for i in legal)
    zones = Counter(
        "back" if y < 10 else "bridge" if y < 16 else "enemy" for i in legal for y in [i["tile_y"]]
    )
    return dict(
        scored=len(items),
        longest_full_wait_s=full_wait(items) if any("candidates" in i and "pts" in i for i in items) else None,
        targets=sum(i.get("targets", 0) for i in items),
        projectiles=sum(i.get("projectiles", 0) for i in items),
        attempts=len(attempts),
        waits=len(items) - len(attempts),
        exceptions=sum(i["kind"] == "error" for i in items),
        wait_rate=(len(items) - len(attempts)) / len(items),
        affordable_rate=sum(i["affordable"] for i in attempts) / len(attempts) if attempts else None,
        legal_rate=len(legal) / len(attempts) if attempts else None,
        tile_rate=sum(i["tile_ok"] for i in attempts) / len(attempts) if attempts else None,
        affordable=sum(i["affordable"] for i in attempts),
        tiles_ok=sum(i["tile_ok"] for i in attempts),
        legal=len(legal),
        rejected=Counter(i["reason"] for i in attempts if i["kind"] == "rejected"),
        cards=cards,
        zones=zones,
        top_tiles=tiles.most_common(5),
        candidate_counts=Counter(c for i in items for c in i.get("candidate_cards", [])),
        policy_ms=percentile([i["policy_ms"] for i in items]),
        forward_ms=percentile([i["forward_ms"] for i in items if "forward_ms" in i]),
        unmapped=Counter(n for i in items for n in i.get("unmapped", [])),
        multi_action=sum(len(i.get("actions", [])) > 1 for i in items),
        allocated_mib=max(i.get("allocated_mib", 0) for i in items),
        reserved_mib=max(i.get("reserved_mib", 0) for i in items),
    )


def report(names=POLICIES):
    result = dict(commit=COMMIT, input_enabled=False, sources={}, policies={}, perturbations={})
    for g in GAMES:
        data = (FRAMES / (g + ".jsonl")).read_bytes()
        games = [json.loads(l)["state"]["vision"] for l in data.splitlines()]
        units = [u for game in games for u in game["units"]]
        result["sources"][g] = dict(
            sha256=hashlib.sha256(data).hexdigest(),
            frames=len(games),
            entities=len(units),
            hp=sum(u["hp_ratio"] is not None for u in units),
            hp_sources={side: Counter(u.get("hp_source", "legacy") for u in units if u["enemy"] == enemy)
                        for side, enemy in (("enemy", True), ("ally", False))},
            ids=len({u["entity_id"] for u in units}),
            opponent=games[-1]["opponent"],
        )
    keys = None
    opportunities = Counter()
    eligible = set()
    for g in GAMES:
        clock = DecisionClock()
        for line in (FRAMES / (g + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            state = restore(row["state"])
            tick = clock.sample(state.vision)
            if tick is not None and tick >= 90 and state.vision.hand_stable:
                eligible.add((g, row["frame_id"], tick))
                opportunities.update(c.name for _, c in affordable_hand(state))
    result["ready_affordable"] = opportunities

    def choice(i):
        return i.get("card"), i.get("tile_x"), i.get("tile_y")

    baselines = {}
    for name in names:
        rows = [json.loads(l) for l in (OUTPUT / (name + ".jsonl")).read_text().splitlines()]
        order = [(r["game"], r["frame"], r["tick"]) for r in rows]
        if len(order) != len(eligible) or set(order) != eligible or (keys is not None and order != keys):
            raise ValueError("Unpaired observations")
        keys = order
        items = [r["item"] for r in rows]
        by_game = {g: stats([r["item"] for r in rows if r["game"] == g]) for g in GAMES}
        overall = stats(items)
        # A replay boundary always ends a wait, even with adjacent device PTS.
        overall["longest_full_wait_s"] = max(
            (v["longest_full_wait_s"] for v in by_game.values() if v["longest_full_wait_s"] is not None),
            default=None,
        )
        result["policies"][name] = dict(
            info=json.loads((OUTPUT / (name + ".json")).read_text()), all=overall, by_game=by_game,
        )
        if name in ("general", "active_il"):
            baselines[name] = items
        if name in (*POLICIES[4:], *EXPERIMENTS):
            ref = "active_il" if name.startswith("active_il") else "general"
            pairs = list(zip(baselines[ref], items, strict=True))
            result["perturbations"][name] = dict(
                reference=ref,
                changed=sum(choice(a) != choice(b) for a, b in pairs),
                gate_changed=sum(a["kind"] != b["kind"] for a, b in pairs),
                union=sum(a["kind"] != "wait" or b["kind"] != "wait" for a, b in pairs),
                card_changed=sum(a.get("card") != b.get("card") for a, b in pairs),
            )
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def deck_smoke(variant="general", sample=False):
    """Check both hands of each configured deck. Synthetic inputs, no game metrics."""
    from clashroyalebuildabot import Cards
    from clashroyalebuildabot.game import ScreenName, State
    from clashroyalebuildabot.game.timer import Timer
    from clashroyalebuildabot.game.towers import Towers
    from .firstlight_adapter import Bridge
    from .vision import CardState, GameState, TowerState

    presets = tomllib.loads((ROOT.parent / "clients.toml").read_text(encoding="utf8"))["decks"]
    with closing(Bridge(variant)) as bridge:
        for label, cards in presets.items():
            policy = FirstLightPolicy(cards, variant, bridge=bridge, sample=sample)
            outputs = []
            for repeat in range(2):
                policy.start(f"{label}-{repeat}")
                trace = []
                for index in (0, 4):
                    names = [cards[(index + 4) % 8], *cards[index : index + 4]]
                    hand = [Cards.by_name(n) for n in names]
                    state = State(
                        [], [], 10, Towers(), Timer(170, False), hand, list(range(4)), ScreenName.IN_GAME
                    )
                    slots = tuple(
                        CardState(c.name, "normal", c.cost, i > 0, 0.99, 5) for i, c in enumerate(hand)
                    )
                    towers = {n: TowerState(None, 0, "stale", None, 0.0) for n, _ in state.towers.items()}
                    state.vision = GameState(
                        index / 16, towers, slots, (), True, 10.0, 0.99, "bar", 170.0, False
                    )
                    policy.observe(Observation(index + 1, state, index / 16))
                    details = policy.decide().details
                    if set(details["candidates"]) != {"0", "1", "2", "3"}:
                        raise ValueError(f"{label} lost legal candidates {details}")
                    trace.append(details["actions"])
                outputs.append(trace)
                policy.end("smoke")
            if outputs[0] != outputs[1]:
                raise RuntimeError("Episode reset did not reproduce the same trajectory")
            print(variant, "sample" if sample else "argmax", label, "8/8 visible candidate slots, repeat OK")


def deployment_smoke():
    """Exercise both live GPU workers on a fixed scene, without Android input."""
    from dataclasses import replace

    game = GAMES[2]
    path = ROOT / "m53_frames" / (game + ".jsonl")
    row = next(obj for obj in map(json.loads, path.read_text().splitlines()) if obj["frame_id"] == 862)
    # Seeds chosen to exercise an infrequent branch. Never use this mock
    # trajectory for policy comparisons or as a source of training data.
    for variant, seed in (("general", 96), ("active_il", 42)):
        state = restore(row["state"])
        state.elixir = 10
        policy = FirstLightPolicy(deck(game), variant, sample=True, seed=seed, read_only=False)
        with closing(Session(policy)) as session:
            receipt = expected = None
            for frame in range(1, 25):
                now = (frame - 1) / 4
                state.vision = replace(state.vision, captured_s=now, elixir=10., time_left=150.)
                out = session.step(Observation(frame, state, now), receipt)
                if expected is not None:
                    if out.get("receipt_status") != "confirmed":
                        raise RuntimeError("Missing deployment acknowledgement")
                    if out.get("receipt_index") == 1:
                        print(variant, "two simulated confirmations, seed", seed)
                        break
                    if out.get("sequence_index") != 1 or out["actions"] != [expected]:
                        raise RuntimeError("Continuation lost or substituted")
                if out["kind"] == "wait":
                    receipt = None
                    continue
                if out["kind"] != "play":
                    raise RuntimeError(f"Invalid play: {out}")
                if len(out["actions"]) == 2:
                    expected = out["actions"][1]
                receipt = Receipt(frame + 1, Play(*out["actions"][0]), "confirmed")
            else:
                raise RuntimeError(f"No verified double deployment for {variant} on this runtime")


if __name__ == "__main__":
    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--extended", action="store_true", help="Use all seven recordings from m5_frames --extended")
    args = parser.parse_args()
    if args.extended:
        GAMES = GAMES + HOLDOUT
        FRAMES = ROOT / "m52_verified_frames"
        OUTPUT = ROOT / "m52_verified_probe"
    OUTPUT.mkdir(exist_ok=True)
    defaults = EXTENDED if args.extended else POLICIES
    for name in args.names or (*defaults, "report"):
        if name == "report":
            report(defaults)
        elif name == "deployments":
            deployment_smoke()
        elif name == "decks":
            if args.extended:
                for variant in ("general", "active_il"):
                    for sampling in (False, True):
                        deck_smoke(variant, sampling)
            else:
                deck_smoke()
        elif name in (*POLICIES, *EXPERIMENTS):
            run(name)
        else:
            parser.error(name)
