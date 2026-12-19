"""Bar association in native MuMu pixels. No labels or recorded actions as inputs."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .layout import MUMU_FULLSCREEN
from .m6_compare import read_crop

THRESHOLD = 0.25
SMALL = {"bat", "skeleton"}
NARROW = {"spear_goblin", "goblin", "princess", "minion", "guard", "ice_spirit"}
TALL = {"balloon", "skeleton_barrel", "lava_hound", "electro_dragon", "goblin_machine"}
BUILDINGS = {
    "cannon", "goblin_hut", "tesla", "inferno_tower", "bomb_tower", "mortar",
    "x_bow", "tombstone", "barbarian_hut", "elixir_collector", "goblin_cage",
}


def readings(rgb, detections):
    result = []
    for d in sorted(detections, key=lambda d: -d["conf"]):
        if d["cls"] or d["conf"] < THRESHOLD:
            continue
        item = read_crop(rgb, d["box"])
        if item is None:
            continue
        # Two overlapping NMS survivors can describe one physical strip.
        l, t, r, b = item["box"]
        if any(
            other["enemy"] == item["enemy"]
            and abs(t + b - y - v) <= 6
            and min(r, u) - max(l, x) >= .7 * min(r - l, u - x)
            for other in result for x, y, u, v in [other["box"]]
        ):
            continue
        result.append(item)
    return result


def distance(box, unit, position):
    x, y = position
    name = unit.unit.name
    if not (-.5 <= x < 18 and -.5 <= y < 32) or name in SMALL:
        return None
    sx, sy = MUMU_FULLSCREEN.tile_to_device_xy(x, y)
    l, t, r, b = box
    width = r - l
    wide = width >= 48
    # A troop's badge is left of its strip. Building bars straddle the footprint.
    anchor = (l + r) / 2 - 8 if wide else l - (12 if width < 29 else 6)
    dx, dy = abs(sx - anchor), sy - (t + b) / 2
    height = 64 if wide or name in BUILDINGS else (58 if width >= 29 else 44)
    if name in TALL:
        height = 100
    elif name == "princess":
        height = 60
    elif name in {"minion", "zappy", "phoenix_egg"}:
        height = 32
    if dx > 40 or dy < 5 or abs(dy - height) > 56:
        return None
    # Narrow strips cluster around 21 px, normal troops around 38 px.
    # Penalize the excess width without making a noisy crop a hard veto.
    width_cost = 1.55 * (width - 21) if name in NARROW and width >= 29 else 0
    return 1.55 * dx + abs(dy - height) + 18 * (wide != (name in BUILDINGS)) + width_cost


def assign(bars, state, positions):
    """Minimum total displacement with an explicit unmatched option per strip."""
    units = [(side, d) for side, group in ((False, state.allies), (True, state.enemies))
             for d in group]
    if not bars or not units:
        return []
    n = len(units)
    if len(positions) != n:
        raise ValueError("Missing unit position")
    costs = np.full((len(bars), n + len(bars)), 80.0)
    for i, bar in enumerate(bars):
        for j, (enemy, unit) in enumerate(units):
            cost = distance(bar["box"], unit, positions[j]) if bar["enemy"] == enemy else None
            costs[i, j] = cost if cost is not None else 1e6
    pairs = []
    solution = linear_sum_assignment(costs)
    optimum = costs[solution].sum()
    for i, j in zip(*solution):
        if j >= n or costs[i, j] >= 80:
            continue
        # Reject near-ties for the whole assignment, including two strips
        # competing for one unit. A local tie can be unique once others match.
        alternative = costs.copy()
        alternative[i, j] = np.inf
        if alternative[linear_sum_assignment(alternative)].sum() - optimum < 2:
            continue
        pairs.append(dict(bars[i], unit=int(j), cost=round(float(costs[i, j]), 3)))
    return pairs
