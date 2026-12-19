"""Causal fireball sightings. Require a moving bright core and a flame trail."""
from dataclasses import dataclass

import cv2
import numpy as np

from .layout import MUMU_FULLSCREEN


@dataclass(frozen=True)
class Flight:
    entity_id: int
    enemy: bool
    x: float
    y: float
    name: str = "fireball"


def cores(rgb):
    hot = cv2.inRange(rgb, (235, 184, 0), (255, 255, 147))
    hot = cv2.morphologyEx(hot, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    for c in cv2.findContours(hot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if 7 <= w <= 33 and 7 <= h <= 34 and 35 < x < 330 and 51 < y < 438 and cv2.contourArea(c) >= 49:
            yield x + w//2, y + h//2


class Fireballs:
    def __init__(self):
        self.previous = []
        self.time = None
        self.sequence = 0

    def update(self, rgb, now):
        dt = now - self.time if self.time is not None else 0
        prev = self.previous if 0.04 <= dt <= .42 else []
        self.time = now
        self.previous = []
        flights = []
        for x, y in cores(rgb):
            matches = []
            for point in prev:
                px, py, track, owner = point
                enemy = y > py
                if owner is not None and owner != enemy:
                    continue
                if not 75*dt <= abs(y-py) <= 380*dt or abs(x-px) > 155*dt+3:
                    continue
                # First detection must originate on the caster's side.
                if track is None and (abs(px-184) > 34 or (py > 174 if enemy else py < 310)):
                    continue
                if track is None and (abs(x-px) > abs(y-py)*.85 or abs(y-py) < 100*dt):
                    continue
                tail = rgb[y-32:y-6, x-18:x+19] if enemy else rgb[y+6:y+32, x-18:x+19]
                if cv2.countNonZero(cv2.inRange(tail, (222, 82, 0), (255, 181, 85))) >= 42:
                    matches.append(point)
            if len(matches) != 1:
                self.previous.append((x, y, None, None))
                continue
            point = matches[0]
            prev.remove(point)
            _, py, track, _ = point
            if track is None:
                self.sequence += 1
                track = self.sequence
            self.previous.append((x, y, track, y > py))
            tx, ty = MUMU_FULLSCREEN.screenshot_xy_to_tile(x, y)
            if -.5 <= tx < 17.5 and -.5 <= ty < 31.5:
                flights.append(Flight(track, y > py, round(tx, 3), round(ty, 3)))
        # A split explosion must never yield two projectiles for one caster.
        return tuple(f for f in flights if sum(q.enemy == f.enemy for q in flights) == 1)


def rolling_logs(rgb):
    # The cylinder has a copper upper surface, a dark lower rim and studs.
    arena = rgb[76:481, :]
    wood = cv2.inRange(arena, (167, 99, 48), (241, 166, 124))
    joined = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, np.ones((3, 11), np.uint8))
    for contour in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if not (39 <= w <= 76 and 3 <= h <= 21 and y >= 6):
            continue
        strip = arena[y-6:y+h+8, x:x+w]
        if cv2.countNonZero(wood[y:y+h, x:x+w]) < w*2.2:
            continue
        rim = cv2.inRange(strip[6+h//2:], (70, 40, 26), (149, 104, 84))
        studs = cv2.inRange(strip, (105, 114, 150), (202, 204, 238))
        if cv2.countNonZero(rim) > 1.8*w and cv2.countNonZero(studs) >= 12:
            yield x+w//2, 76+y+h//2+3


class Logs:
    """Require three observations with near-constant lane and rolling speed."""

    def __init__(self):
        self.time = None
        self.previous = []
        self.sequence = 0

    def update(self, rgb, now):
        dt = now - self.time if self.time is not None else 0
        prev = self.previous if .045 <= dt <= .45 else []
        self.time = now
        self.previous = []
        flights = []
        for x, y in rolling_logs(rgb):
            matches = [(px, py, track, owner, hits) for px, py, track, owner, hits in prev
                       if abs(px-x) <= 6 and max(3, 38*dt) <= abs(py-y) <= 104*dt+2
                       and (owner is None or (y > py) == owner)]
            if len(matches) != 1:
                self.previous.append((x, y, None, None, 1))
                continue
            point = matches[0]
            prev.remove(point)
            _, py, track, _, hits = point
            enemy = y > py
            if track is None:
                self.sequence += 1
                track = 10000+self.sequence
            self.previous.append((x, y, track, enemy, hits+1))
            if hits < 2:
                continue
            # Two adjacent Wall Breakers also have a moving brown silhouette.
            # A real log has a continuous surface across most of the lane.
            center = rgb[y-7:y+4, max(0, x-26):x+26]
            wood = cv2.inRange(center, (167, 99, 48), (241, 166, 124))
            if np.count_nonzero((wood > 0).sum(axis=0) >= 2) < 30:
                continue
            tx, ty = MUMU_FULLSCREEN.screenshot_xy_to_tile(x, y)
            if -.5 <= tx < 17.5 and -.5 <= ty < 31.5:
                flights.append(Flight(track, enemy, round(tx, 3), round(ty, 3), "the_log"))
        return tuple(flights)
