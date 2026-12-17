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
from .m5_frames import ROOT, GAMES, deck, native
from .policies import Observation, Receipt, Session, make_policy

POLICIES = ("crbab", "katacr", "general", "active_il", "no_hp", "targets", "projectile")
OUTPUT = ROOT / "m5_probe"


def run(name):
    random.seed(42)
    configured = deck(GAMES[0])
    if name in ("crbab", "katacr"):
        policy = make_policy(name, configured)
    else:
        policy = FirstLightPolicy(
            configured,
            "active_il" if name == "active_il" else "general",
            probe=name if name in POLICIES[4:] else "base",
        )
    path = OUTPUT / (name + ".jsonl")
    tmp = path.with_suffix(".tmp")
    with closing(Session(policy)) as session, tmp.open("w") as out:
        for game in GAMES:
            if deck(game) != configured:
                raise ValueError(game)
            session.start(game)
            clock = DecisionClock()
            lines = (ROOT / "m5_frames" / (game + ".jsonl")).read_text().splitlines()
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
        info = getattr(getattr(policy, "bridge", None), "info", {})
        (OUTPUT / (name + ".json")).write_text(json.dumps(info, indent=2))
    tmp.replace(path)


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


def report():
    result = dict(commit=COMMIT, input_enabled=False, sources={}, policies={}, perturbations={})
    for g in GAMES:
        data = (ROOT / "m5_frames" / (g + ".jsonl")).read_bytes()
        games = [json.loads(l)["state"]["vision"] for l in data.splitlines()]
        units = [u for game in games for u in game["units"]]
        result["sources"][g] = dict(
            sha256=hashlib.sha256(data).hexdigest(),
            frames=len(games),
            entities=len(units),
            hp=sum(u["hp_ratio"] is not None for u in units),
            ids=len({u["entity_id"] for u in units}),
            opponent=games[-1]["opponent"],
        )
    keys = None
    opportunities = Counter()
    eligible = set()
    for g in GAMES:
        clock = DecisionClock()
        for line in (ROOT / "m5_frames" / (g + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            state = restore(row["state"])
            tick = clock.sample(state.vision)
            if tick is not None and tick >= 90 and state.vision.hand_stable:
                eligible.add((g, row["frame_id"], tick))
                opportunities.update(c.name for _, c in affordable_hand(state))
    result["ready_affordable"] = opportunities

    def choice(i):
        return i.get("card"), i.get("tile_x"), i.get("tile_y")

    for name in POLICIES:
        rows = [json.loads(l) for l in (OUTPUT / (name + ".jsonl")).read_text().splitlines()]
        order = [(r["game"], r["frame"], r["tick"]) for r in rows]
        if len(order) != len(eligible) or set(order) != eligible or (keys is not None and order != keys):
            raise ValueError("Unpaired observations")
        keys = order
        items = [r["item"] for r in rows]
        result["policies"][name] = dict(
            info=json.loads((OUTPUT / (name + ".json")).read_text()),
            all=stats(items),
            by_game={g: stats([r["item"] for r in rows if r["game"] == g]) for g in GAMES},
        )
        if name == "general":
            baseline = items
        if name in POLICIES[4:]:
            pairs = list(zip(baseline, items, strict=True))
            result["perturbations"][name] = dict(
                changed=sum(choice(a) != choice(b) for a, b in pairs),
                gate_changed=sum(a["kind"] != b["kind"] for a, b in pairs),
                union=sum(a["kind"] != "wait" or b["kind"] != "wait" for a, b in pairs),
                card_changed=sum(a.get("card") != b.get("card") for a, b in pairs),
            )
    (OUTPUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def deck_smoke():
    """Check both hands of each configured deck. Synthetic inputs, no game metrics."""
    from clashroyalebuildabot import Cards
    from clashroyalebuildabot.game import ScreenName, State
    from clashroyalebuildabot.game.timer import Timer
    from clashroyalebuildabot.game.towers import Towers
    from .firstlight_adapter import Bridge
    from .vision import CardState, GameState, TowerState

    presets = tomllib.loads((ROOT.parent / "clients.toml").read_text(encoding="utf8"))["decks"]
    with closing(Bridge("general")) as bridge:
        for label, cards in presets.items():
            policy = FirstLightPolicy(cards, bridge=bridge)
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
            print(label, "8/8 visible candidate slots, repeat OK")


if __name__ == "__main__":
    logger.remove()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    for name in args.names or (*POLICIES, "report"):
        if name == "report":
            report()
        elif name == "decks":
            deck_smoke()
        elif name in POLICIES:
            run(name)
        else:
            parser.error(name)
