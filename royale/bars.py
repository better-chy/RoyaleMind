"""Visible RGB health strips in the MuMu full-screen layout, no synthetic HP bars."""
import base64

import cv2
import numpy as np

from .layout import MUMU_FULLSCREEN

# Bounds of the strip without the level icon, in 368 x 652 reference pixels.
# The colored core is used to reject hidden bars and obscuring overlays.
TOWERS = {
    "left_enemy_princess": (73, 95, 115, 103),
    "right_enemy_princess": (266, 95, 308, 103),
    "left_ally_princess": (73, 403, 115, 411),
    "right_ally_princess": (266, 403, 308, 411),
    "ally_king": (163, 491, 219, 499),
    "enemy_king": (163, 19, 219, 27),
}


def _colors(rgb, enemy):
    # RGB ranges for remaining life and the depleted track, including H.264 bleed.
    if enemy:
        full = cv2.inRange(rgb, (170, 20, 41), (255, 105, 139))
        empty = cv2.inRange(rgb, (73, 31, 42), (147, 80, 102))
    else:
        full = cv2.inRange(rgb, (39, 125, 177), (157, 230, 255))
        empty = cv2.inRange(rgb, (32, 49, 82), (92, 115, 154))
    return full, cv2.bitwise_or(full, empty)


def _patch(rgb, box):
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = (round(v*s) for v, s in zip(box, (w/368, h/652)*2))
    crop = cv2.resize(rgb[y0:y1, x0:x1], (24, 8), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    return base64.b64encode(gray.tobytes()).decode("ascii")


def _unit_strips(reference, enemy):
    # Prefer runs of 3+ consecutive filled pixels with a long horizontal track.
    full, track = _colors(reference, enemy)
    core = cv2.morphologyEx(track, cv2.MORPH_OPEN, np.ones((2, 13), np.uint8))
    boxes = []
    for x, y, w, h in (cv2.boundingRect(c) for c in
                       cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]):
        if not (14 <= w <= 33 and 2 <= h <= 7 and 40 < y < 475):
            continue
        if any(x < r and x+w > l and y < b and y+h > t for l,t,r,b in TOWERS.values()):
            continue
        if cv2.countNonZero(full[y:y+h, x:x+6]) < 3:
            continue
        # Reject scenery with no level badge (bright digits just to the left).
        badge = reference[y-3:y+h+3, max(0, x-12):x]
        if not badge.size or np.count_nonzero(badge.min(axis=2) >= 185) < 3:
            continue
        boxes.append((x, y-1, x+w, y+h+1))
    return sorted(boxes)


def _tower_box(ref, name, box):
    """Observed enemy princess-tower tracks can sit 5 reference pixels higher."""
    if not name.endswith("enemy_princess"):
        return box
    l, t, r, b = box
    roi = ref[t-7:b+3, l:r]
    full, track = _colors(roi, True)
    # Anchor the lower edge of the track on contiguous, mostly red rows.
    density = (track > 0).mean(axis=1)
    candidates = [i for i in range(1, len(density)) if min(density[i-1:i+1]) >= .68
                  and cv2.countNonZero(full[i-1:i+1]) >= 3]
    if not candidates:
        return box
    shift = max(-5, min(2, t-7+candidates[-1]+2-b))
    return l, t+shift, r, b+shift


def extract_bars(rgb, state, *, align=True):
    """Unit order matches Features.encode. One strip can match at most one unit."""
    if rgb.dtype != np.uint8 or rgb.shape not in ((652, 368, 3), (1280, 720, 3)):
        raise ValueError("Bar extraction requires MuMu RGB at 720x1280 or 368x652")
    ref = rgb if rgb.shape[0] == 652 else cv2.resize(rgb, (368, 652), interpolation=cv2.INTER_AREA)
    result = {}
    idx = 0
    for name, tower in state.towers.items():
        if tower.hp == 0:
            continue
        box = TOWERS[name]
        if align:
            box = _tower_box(ref, name, box)
        l, t, r, b = box
        full, track = _colors(ref[t:b, l:r], "enemy" in name)
        if (track > 0).mean(axis=1).max() >= .63 and cv2.countNonZero(full) >= 3:
            result[idx] = _patch(rgb, box)
        idx += 1
    towers = len(result)
    for unit, _, box, _, _ in _matched_strips(ref, state):
        result[idx+unit] = _patch(rgb, box)
    return result, {"towers": towers, "units": len(result)-towers}


def _matched_strips(ref, state):
    # Kata skips off-board rows. GameState retains their original indices.
    original, idx = -1, 0
    matched = set()
    for side, detections in enumerate((state.allies, state.enemies)):
        candidates = _unit_strips(ref, side) if detections else []
        pairs = []
        for d in detections:
            original += 1
            x, y = d.position.tile_x, d.position.tile_y
            if not (0 <= x < 18 and 0 <= y < 32):
                continue
            sx, sy = MUMU_FULLSCREEN.tile_to_screenshot_xy(x, y)
            for box in candidates:
                l, t, r, b = box
                dx, dy = abs((l+r)/2 - 4 - sx), sy - (t+b)/2
                if dx <= 15 and 9 <= dy <= 61:
                    pairs.append((dx*2 + abs(dy-34), idx, original, box))
            idx += 1
        taken = set()
        for score, unit, source, box in sorted(pairs):
            if box not in taken and unit not in matched:
                matched.add(unit)
                yield unit, source, box, side, score
                taken.add(box)


def unit_health(ref, state):
    """Measure the fraction of the visible RGB track filled, excluding badge and outline."""
    health = {}
    for _, source, (l, t, r, b), side, score in _matched_strips(ref, state):
        full, track = _colors(ref[t:b, l:r], side)
        core = (track > 0).mean(axis=1) >= .75
        if core.sum() < 2:
            continue
        fill = (full[core] > 0).mean(axis=0)
        # Fit a left-filled strip, penalizing bright spots beyond the edge.
        edge = int(np.argmax(np.r_[0., np.cumsum(2*fill-1)]))
        error = np.abs(fill - (np.arange(len(fill)) < edge)).mean()
        if error < .22 and edge:
            health[source] = round(edge/len(fill), 3), round(float((1-error)*(.9-score/100)), 3)
    return health
