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


def _unit_colors(rgb, enemy, *, flashes=False):
    # Compression darkens the last few HP pixels and the depleted part of
    # small bars. Keep the tower calibration independent.
    full, track = _colors(rgb, enemy)
    if enemy:
        empty = cv2.inRange(rgb, (62, 22, 34), (119, 67, 93))
        empty |= cv2.inRange(rgb, (104, 14, 36), (151, 48, 70))
        faint = cv2.inRange(rgb, (156, 26, 43), (255, 102, 143))
        # Hit flashes turn the filled segment pale pink. Accept them only
        # when a depleted red track follows on the same scanline.
        pink = cv2.inRange(rgb, (245, 192, 215), (255, 229, 255))
        if flashes:
            # Compact white level digits are never a bright HP segment.
            bright = cv2.inRange(rgb, (228, 144, 162), (255, 255, 255))
            pink |= cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((1, 7), np.uint8))
            faint |= cv2.inRange(rgb, (202, 100, 109), (255, 128, 166))
        right = cv2.dilate(empty, np.ones((1, 21), np.uint8), anchor=(0, 0))
        faint |= pink & right
        # The pixel between a flash and its dark tail is often blended.
        track |= cv2.dilate(pink & right, np.ones((1, 3), np.uint8), anchor=(2, 0)) & right
    else:
        empty = cv2.inRange(rgb, (23, 42, 76), (87, 107, 155))
        faint = cv2.inRange(rgb, (47, 112, 165), (160, 221, 255))
    return full | faint, track | empty | faint


def _bright_edge(edge):
    r, g, b = edge.astype(np.int16).T
    return np.count_nonzero((r >= 190) & (g >= 152) & (b >= 168) & (r >= g)) >= 2


def _critical_width(left, full):
    # Compression may disconnect the final 1-3 fill columns from the dark
    # track. Never infer a positive HP value from an empty track alone.
    width = 0
    for d in (1, 2, 3):
        if not _bright_edge(left[:, -d]) and np.count_nonzero(full[:, -d]) < 2:
            if d == 1:
                continue
            break
        width = d
    return width


def _unit_strips(reference, enemy, *, flashes=False):
    # Require a horizontal track, filled edge and independent level badge.
    full, track = _unit_colors(reference, enemy, flashes=flashes)
    core = cv2.morphologyEx(track, cv2.MORPH_OPEN, np.ones((2, 8), np.uint8))
    boxes = []
    for x, y, w, h in (cv2.boundingRect(c) for c in
                       cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]):
        # OpenCV centres even kernels on the lower-right pixel. Opening
        # shifts both axes by one pixel, a 10% error on small strips.
        x, y = x-1, y-1
        if x < 0:
            continue
        if not ((8 if enemy else 14) <= w <= 33 and 2 <= h <= 7 and 40 < y < 475):
            continue
        if any(x < r and x+w > l and y < b and y+h > t for l,t,r,b in TOWERS.values()):
            continue
        if cv2.countNonZero(full[y:y+h, x:x+5]) < 2:
            # At critical HP the flash can occupy only one column. Require
            # a long depleted track and a separate badge to its left.
            if not (flashes and enemy and 16 <= w <= 28 and h >= 3 and x >= 15):
                continue
            distance = _critical_width(reference[y:y+h, x-3:x], full[y:y+h, x-3:x])
            if not distance:
                continue
            x, w = x-distance, w+distance
        # Reject scenery with no level badge (bright digits just to the left).
        badge = reference[y-3:y+h+3, max(0, x-12):x]
        if not badge.size or np.count_nonzero(badge.min(axis=2) >= 185) < (7 if w < 14 else 3):
            continue
        if w < 14:
            if flashes and h < 3:
                continue
            # Reject fragments of a badge or sprite without a depleted tail.
            tail = track[y:y+h, x+w-3:x+w] & ~full[y:y+h, x+w-3:x+w]
            if cv2.countNonZero(tail) < 2:
                continue
        boxes.append((x, y-1, x+w, y+h+1))
    return sorted(boxes)


def _recover_strips(ref, enemy, previous):
    """Look for the central fill rows when a border merges with a badge.

    Require a level label or a recent track, plus a coloured outline. A level marker by itself says nothing about current HP.
    """
    if enemy:
        fill = cv2.inRange(ref, (192, 20, 40), (255, 115, 148))
        bright = cv2.inRange(ref, (216, 144, 171), (255, 241, 255))
        empty = cv2.inRange(ref, (54, 25, 33), (119, 66, 88))
        # A dim last hitpoint can occupy a single column. It must
        # directly precede a long depleted segment on the same row.
        tail = cv2.morphologyEx(empty, cv2.MORPH_OPEN, np.ones((1, 7), np.uint8))
        faint = cv2.inRange(ref, (152, 18, 35), (191, 85, 121))
        fill |= faint & cv2.dilate(tail, np.ones((1, 3), np.uint8), anchor=(0, 0))
        outline = cv2.inRange(ref, (88, 5, 14), (169, 63, 90))
    else:
        fill = cv2.inRange(ref, (39, 118, 170), (158, 237, 255))
        bright = cv2.inRange(ref, (150, 203, 230), (247, 255, 255))
        empty = cv2.inRange(ref, (32, 43, 77), (92, 109, 151))
        outline = cv2.inRange(ref, (3, 34, 62), (69, 106, 160))
    # Digits can be white too. Only admit horizontal flashes.
    fill |= cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((1, 5), np.uint8))
    core = cv2.morphologyEx(fill | empty, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((2, 9), np.uint8))
    for contour in cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        y -= 1
        if not (9 <= w <= 31 and 2 <= h <= 6 and x >= 10 and 40 < y < 475):
            continue
        if any(x < r and x+w > l and y < b and y+h > t for l, t, r, b in TOWERS.values()):
            continue
        badge = ref[y-3:y+h+3, x-10:x]
        obscured = np.count_nonzero(badge.min(axis=2) >= 178) < 7
        if obscured and not previous:
            continue
        # The dark outline distinguishes near-full flashes from text.
        border = outline[[y-1, y+h], x:x+w].sum(axis=1).max() / 255
        if border < .54*w:
            continue
        colored = fill[y:y+h, x:x+w] > 0
        dark = empty[y:y+h, x:x+w] > 0
        if (colored | dark).mean() < .82:
            continue
        fraction = colored.mean(axis=0)
        start = next((j for j in range(3) if fraction[j] >= .5), None)
        if start is None:
            continue
        fraction = fraction[start:]
        edge = int(np.argmax(np.r_[0., np.cumsum(2*fraction-.99)]))
        error = np.abs(fraction - (np.arange(len(fraction)) < edge)).mean()
        if not edge or error > .16:
            continue
        if enemy and w-start < 14 and edge > 1 and w-start >= 11:
            # The red left border frequently merges with the first fill
            # column of a ten-pixel strip. Trim only the excess columns.
            trim = min(w-start-10, edge-1)
            start += trim
            edge -= trim
            fraction = fraction[trim:]
        if edge < len(fraction):
            if dark[:, start+edge:].mean() < .65:
                continue
        elif w < 16 or w > 22 or border < .8*w:
            continue
        box = x+start, y-1, x+w, y+h+1
        ratio = round(edge/len(fraction), 3)
        owner = None
        if obscured:
            # A missing badge may be bridged for one frame only. Require
            # fresh pixel evidence, consistent width and a unique track.
            if edge >= len(fraction) or border < .75*w or h < 3:
                continue
            nearby = [i for i, (team, (l, t, r, b), hp) in previous.items()
                      if enemy == team and abs(r-l-len(fraction)) <= 2
                      and abs(l-box[0]) <= 8 and abs(t-box[1]) <= 8 and ratio <= hp+.12]
            if len(nearby) != 1:
                continue
            owner = nearby[0]
        yield box, (ratio, (.72 if obscured else .88)-error), owner


def raised_enemy_hud(ref):
    """Some tower troops lift both HP strips by 15 px and the king by 9."""
    def present(x, y):
        _, track = _colors(ref[y:y+6, x:x+40], True)
        return np.count_nonzero((track > 0).mean(axis=1) >= .70) >= 3
    return all(present(x, 82) and not present(x, 97) for x in (74, 267))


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
    raised = align and raised_enemy_hud(ref)
    idx = 0
    for name, tower in state.towers.items():
        if tower.hp == 0:
            continue
        box = TOWERS[name]
        if raised and "enemy" in name:
            shift = 9 if name.endswith("king") else 15
            box = (box[0], box[1]-shift, box[2], box[3]-shift)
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


def _matched_strips(ref, state, *, readings=None, previous=None, anchors=None, measured=None):
    """Provide measured (side, reference box) keys only for offline detector comparisons."""
    # Kata skips off-board rows. GameState retains their original indices.
    original, idx = -1, 0
    matched = set()
    for side, detections in enumerate((state.allies, state.enemies)):
        if measured is not None:
            candidates = [box for team, box in measured if team == side]
            readings = measured
            recovered = {}
        else:
            candidates = _unit_strips(ref, side, flashes=readings is not None) if detections else []
        if readings is not None and measured is None:
            for box in candidates:
                l, t, r, b = box
                value = _measure(ref[t:b, l:r], side, flashes=True)
                if value is not None:
                    readings[side, box] = value
            # An unreadable strip must not consume the unit before another
            # overlapping, readable candidate has been considered.
            candidates = [box for box in candidates if (side, box) in readings]
            recovered = {}
            extra = _recover_strips(ref, side, previous) if detections else ()
            for box, value, owner in extra:
                l, t, r, b = box
                if any(x < r and l < right and y < b-1 and t < bottom-1
                       for x, y, right, bottom in candidates):
                    continue
                candidates.append(box)
                recovered[box] = owner
                readings[side, box] = value
        pairs = []
        for d in detections:
            original += 1
            x, y = d.position.tile_x, d.position.tile_y
            if not (0 <= x < 18 and 0 <= y < 32):
                continue
            sx, sy = MUMU_FULLSCREEN.tile_to_screenshot_xy(x, y)
            for box in candidates:
                l, t, r, b = box
                # Short troop strips start to the right of the badge.
                # Large building bars are centred over the building.
                wide = r-l >= 24
                anchor = (l+r)/2 - 4 if wide else l-3
                dx, dy = abs(anchor - sx), sy - (t+b)/2
                height = 32 if wide or side else 23
                # Very fast troops can carry a displaced badge for one
                # frame. Only allow the extra margin on a full-length strip.
                if 18 <= r-l <= 23 and 24 <= dy <= 45:
                    dx = min(dx, abs((l+r)/2 - sx) + 1)
                if readings is not None and side:
                    if d.unit.name in {"skeleton_barrel", "balloon", "lava_hound", "goblin_machine"}:
                        height = 51
                    elif d.unit.name == "zappy":
                        height = 19
                    elif d.unit.name in {"bat", "skeleton"} and r-l >= 14:
                        continue
                if readings is not None and box in recovered:
                    if recovered[box] not in (None, original) or d.unit.name in {"bat", "skeleton"}:
                        continue
                    if r-l < 14:
                        if d.unit.name in {"elixir_golem_medium", "elixir_golem_large"}:
                            continue
                        height = 21
                    if dx > 12 or abs(dy-height) > 20:
                        continue
                cost = dx*2 + abs(dy-height)
                if dx <= 15 and 5 <= dy <= max(61, height+16) and (readings is None or cost <= 45):
                    pairs.append((cost, idx, original, box))
            idx += 1
        taken = set()
        for score, unit, source, box in sorted(pairs):
            if box not in taken and unit not in matched:
                matched.add(unit)
                if anchors is not None and recovered.get(box) is None:
                    anchors[source] = (side, box, readings[side, box][0])
                yield unit, source, box, side, score
                taken.add(box)


def _measure(patch, enemy, *, flashes=False):
    full, track = _unit_colors(patch, enemy, flashes=flashes)
    if flashes and enemy and patch.shape[1] >= 17:
        for j in range(3):
            if _bright_edge(patch[1:-1, j]):
                full[:, j] = 255
    core = (track > 0).mean(axis=1) >= .75
    if core.sum() < 2:
        return None
    # Drop border rows when two or more central rows have stronger evidence.
    strength = (full[core] > 0).sum(axis=1)
    rows = full[core]
    if len(rows) >= 3 and np.count_nonzero(strength >= 1) >= 2:
        rows = rows[strength >= 1]
        # Suppress an isolated bright horizontal flash below two agreeing rows.
        lengths = (rows > 0).sum(axis=1)
        consistent = np.abs(lengths - np.median(lengths)) <= 2
        if consistent.sum() >= 2:
            rows = rows[consistent]
    fill = (rows > 0).mean(axis=0)
    start = next((i for i, v in enumerate(fill[:4]) if v >= .5), 0)
    fill = fill[start:]
    edge = int(np.argmax(np.r_[0., np.cumsum(2*fill-.99)]))
    error = np.abs(fill - (np.arange(len(fill)) < edge)).mean()
    if error < .22 and edge:
        return round(edge/len(fill), 3), 1-error
    return None


def unit_health(ref, state, *, previous=None, anchors=None, direct=None):
    """Measure the fraction of the visible RGB track filled, excluding badge and outline."""
    health, readings = {}, {}
    for _, source, box, side, score in _matched_strips(
        ref, state, readings=readings, previous=previous, anchors=anchors
    ):
        ratio, quality = readings[side, box]
        if direct is not None:
            direct.append(dict(unit=source, box=box, hp=ratio, enemy=bool(side)))
        health[source] = ratio, round(float(quality*(.9-score/100)), 3)
    return health
