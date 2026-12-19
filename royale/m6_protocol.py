"""Shared R3 identity and game partition for offline prediction and scoring."""

import hashlib
import json
from pathlib import Path
import re

from clashroyalebuildabot import Cards

from . import m6_owner
from .m6_data import TRAIN, VAL
from .m6_sample import DEV
from .m6_worker import ENGINE_SHA

BRAINS = ("general", "active_il")
SEALED = {"bec209df", "db306a84"}
FREEZE = "45ccf7e05f4977dbb92ecd9e7a612fb0d5b30724"
OWNER_SHA = "caed108bf1d1720c0a696594565de00c8778f5a2a34395b3abebac035da90fb6"


def candidate_id():
    # Normalize checkout line endings only. R2 and R3 share the same engine.
    source = Path(m6_owner.__file__).read_text(encoding="utf8").encode()
    actual = hashlib.sha256(source).hexdigest()
    if actual != OWNER_SHA:
        raise ValueError("Ownership code differs from the R3 freeze")
    return dict(freeze=FREEZE, owner_sha256=actual, engine_sha256=ENGINE_SHA)


def partition(samples, *, dev_limit=None):
    selected = {}
    for i, s in enumerate(samples):
        game, fid = s["game"], s["frame_id"]
        suffix = game.split("-")[-1].casefold()
        if suffix in SEALED:
            raise ValueError("Round-two games are sealed")
        if (suffix in (*DEV, *TRAIN, *VAL)) != (dev_limit is not None):
            raise ValueError("Development and evaluation games must remain separate")
        if (not re.fullmatch(r"20[0-9]{6}T[0-9]{6}Z-[0-9a-f]{8}", game)
                or type(fid) is not int or fid < 1 or s["id"] != i
                or fid in selected.setdefault(game, set())):
            raise ValueError("Invalid sample")
        selected[game].add(fid)
    if not selected:
        raise ValueError("No games")
    return selected


def independent_decks(root, samples, meta):
    """Require a full frozen replay and verify actual deck composition before labels."""
    games = partition(samples)
    if "dev_limit" not in meta or meta["dev_limit"] is not None or meta.get("input_enabled") is not False:
        raise ValueError("Expected a full no-click replay")
    if meta.get("candidate_id") != candidate_id() or meta.get("engine") != ENGINE_SHA:
        raise ValueError("Wrong or missing R3 candidate")
    decks = set()
    for game in games:
        manifest = json.loads((root / game / "manifest.json").read_text(encoding="utf8"))
        deck = manifest["configured_deck"]
        if (manifest.get("session_id") != game or not isinstance(deck, list)
                or len(deck) != 8 or len(set(deck)) != 8
                or any(Cards.by_name(name).name != name for name in deck)):
            raise ValueError(f"Invalid recording or configured deck for {game}")
        for brain in BRAINS:
            report = meta.get("brains", {}).get(brain, {}).get(game, {})
            if report.get("deck") != deck:
                raise ValueError(f"Replay deck mismatch for {game}/{brain}")
        decks.add(tuple(sorted(deck)))
    if len(decks) < 3:
        raise ValueError("R3 requires at least three distinct configured decks")
    return len(decks)
