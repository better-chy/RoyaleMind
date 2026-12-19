"""Offline native-resolution measurements and weak labels. No policy dependencies."""

import cv2
import numpy as np


def masks(rgb, enemy):
    def color(low, high):
        return cv2.inRange(rgb, low, high)

    if enemy:
        edge = color((73, 0, 0), (160, 47, 72))
        fill = color((165, 10, 40), (255, 123, 154)) | color(
            (224, 136, 155), (255, 245, 255)
        )
        empty = color((59, 21, 34), (142, 80, 105))
    else:
        edge = color((0, 19, 55), (53, 88, 149))
        fill = color((36, 125, 172), (205, 249, 255)) | color(
            (150, 210, 235), (254, 255, 255)
        )
        empty = color((32, 46, 77), (97, 120, 162))
    return edge, fill, empty


def fit(fill, empty):
    """Fit a filled prefix and depleted suffix across the inner rows."""
    if min(fill.shape) < 2:
        return None
    lit = (fill > 0).mean(axis=0)
    dark = (empty > 0).mean(axis=0)
    score = np.r_[0, np.cumsum(lit - dark)] + dark.sum()
    end = int(score.argmax())
    if not end or score[end] < 0.74 * len(lit):
        return None
    return round(end / len(lit), 4)


def find_bars(rgb):
    if rgb.shape != (1280, 720, 3):
        raise ValueError("Expected a 720x1280 RGB screenshot")
    white = cv2.inRange(rgb, (174, 174, 174), (255, 255, 255))
    result = []
    for side in (True, False):
        edge, fill, empty = masks(rgb, side)
        # The inner strip is six native rows tall. Search for its paired outlines.
        edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((1, 5), "uint8"))
        paired = edge[:-8] & edge[8:]
        paired = cv2.morphologyEx(paired, cv2.MORPH_OPEN, np.ones((1, 13), "uint8"))
        for c in cv2.findContours(paired, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            x, y, w, h = cv2.boundingRect(c)
            if not (15 <= w <= 68 and 75 < y < 937 and x > 18 and h <= 5):
                continue
            cy = y + h // 2 + 4
            if cv2.countNonZero(white[cy - 10 : cy + 10, x - 20 : x + 2]) < 16:
                continue
            # Trim outline on right, where it wraps around the depleted end.
            a, b = x, x + w - 1
            yy = slice(cy - 2, cy + 2)
            for _ in range(4):
                if (fill[yy, a] > 0).mean() >= 0.5:
                    break
                a += 1
            hp = fit(fill[yy, a:b], empty[yy, a:b])
            if hp is not None:
                result.append({"box": [a, cy - 5, b, cy + 5], "enemy": side, "hp": hp})
    return result
