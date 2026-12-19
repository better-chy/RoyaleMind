"""M6 weak supervision for an offline feasibility experiment, never ground truth."""

from collections import Counter
from hashlib import sha256

import cv2
import numpy as np

from .bars import _measure, _recover_strips, _unit_strips
from .m6_native import find_bars
from .m6_sample import DEV, OUT, RUNS, records, write

# Fixed game lists prevent silent contamination when more recordings arrive.
TRAIN = (
    "e6fb1736",
    "61016c19",
    "9280313b",
    "8fd6ae1e",
    "9f80ff43",
    "f0bd35a3",
    "2422ae4b",
    "97a7c1d5",
)
VAL = ("b38eafa5", "1c8907dd")
DATA = OUT / "pilot"
TOP, BOTTOM = 64, 1024


def native_box(box):
    return [round(v * s) for v, s in zip(box, (720 / 368, 1280 / 652) * 2)]


def close(a, b):
    l, t, r, d = a
    x, y, u, v = b
    return abs(l + r - x - u) <= 24 and abs(t + d - y - v) <= 12


def scaled(rgb):
    found = []
    for side in (False, True):
        for box in _unit_strips(rgb, side, flashes=True):
            l, t, r, b = box
            val = _measure(rgb[t:b, l:r], side, flashes=True)
            found.append(
                {"box": native_box(box), "enemy": side, "hp": val[0] if val else None}
            )
        for box, (hp, _), _ in _recover_strips(rgb, side, None):
            found.append({"box": native_box(box), "enemy": side, "hp": hp})
    return found


def union(*groups):
    rows = []
    for group in groups:
        for bar in group:
            if not any(
                bar["enemy"] == b["enemy"] and close(bar["box"], b["box"]) for b in rows
            ):
                rows.append(bar)
    return rows


def weak_labels(rgb):
    low = scaled(cv2.resize(rgb, (368, 652), interpolation=cv2.INTER_AREA))
    found = union([v for v in low if v["hp"] is not None], find_bars(rgb))
    labels = []
    for item in found:
        l, t, r, b = item["box"]
        if not (15 <= r - l <= 68 and TOP + 12 < t < 936 and l >= 21):
            continue
        cy = (t + b) // 2
        if (145 <= cy <= 199 or 788 <= cy <= 812) and (
            132 <= l <= 152 or 500 <= l <= 530
        ):
            continue
        labels.append((0, l, cy - 5, r, cy + 5))
    # Independent digit search includes badges without a visible bar.
    white = cv2.inRange(rgb, (186, 186, 186), (255, 255, 255))
    digit = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    for c in cv2.findContours(digit, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if not (6 <= w <= 18 and 8 <= h <= 15 and 27 < x < 680 and 115 < y < 921):
            continue
        cx, cy = x + w // 2, y + h // 2
        chip = rgb[cy - 10 : cy + 10, cx - 9 : cx + 9]
        red = cv2.inRange(chip, (97, 0, 8), (248, 95, 142))
        blue = cv2.inRange(chip, (0, 27, 79), (115, 177, 255))
        if (
            max(cv2.countNonZero(red), cv2.countNonZero(blue)) >= 104
            and cv2.countNonZero(white[y : y + h, x : x + w]) >= 31
        ):
            labels.append((1, cx - 9, cy - 10, cx + 9, cy + 10))
    return labels


def fmt(label):
    cls, x, y, r, b = label
    coords = (
        (x + r) / 1440,
        ((y + b) / 2 - TOP) / (BOTTOM - TOP),
        (r - x) / 720,
        (b - y) / (BOTTOM - TOP),
    )
    if not (0 <= x < r <= 720 and TOP <= y < b <= BOTTOM):
        raise ValueError(label)
    return str(cls) + " " + " ".join(f"{s:.7f}" for s in coords)


def outside_hud(label):
    cls, x, y, r, b = label
    cx, cy = (x + r) / 2, (y + b) / 2
    if cls == 1:
        # King's sleeve, princess tower digits and fixed tower equipment icons.
        if 302 <= cx <= 415 and (cy > 814 or cy < 164):
            return False
        if (115 <= cx <= 231 or 488 <= cx <= 605) and (
            128 <= cy <= 206 or 774 <= cy <= 824
        ):
            return False
    return True


def prepare():
    if len(set(DEV + TRAIN + VAL)) != len(DEV + TRAIN + VAL):
        raise ValueError("Game overlap")
    if (DATA / "index.jsonl").exists():
        raise FileExistsError(
            "Keep prior labels and caches. Use an empty pilot directory."
        )
    seen = set()
    rows = []
    for split, suffixes in [("train", TRAIN), ("val", VAL)]:
        counts = Counter()
        for key in ("images", "labels"):
            (DATA / key / split).mkdir(exist_ok=True, parents=True)
        for suffix in suffixes:
            (game,) = RUNS.glob("20*-" + suffix)
            events = records(game.name)
            for index in np.linspace(0, len(events) - 1, 100, dtype=int):
                row = events[index]
                blob = (game / row["native_image"]).read_bytes()
                digest = sha256(blob).hexdigest()
                if digest != row["native_sha256"] or digest in seen:
                    raise ValueError(digest)
                seen.add(digest)
                rgb = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR_RGB)
                labels = [label for label in weak_labels(rgb) if outside_hud(label)]
                stem = f"{game.name}_{row['frame_id']:06d}"
                path = DATA / "images" / split / (stem + ".png")
                if not cv2.imwrite(
                    str(path),
                    rgb[TOP:BOTTOM, :, ::-1],
                    [cv2.IMWRITE_PNG_COMPRESSION, 1],
                ):
                    raise OSError(path)
                (DATA / "labels" / split / (stem + ".txt")).write_text(
                    "".join(fmt(l) + "\n" for l in labels), encoding="ascii"
                )
                rows.append(
                    {
                        "split": split,
                        "game": game.name,
                        "frame_id": row["frame_id"],
                        "sha256": digest,
                        "weak": labels,
                    }
                )
                counts.update(l[0] for l in labels)
            print(split, game.name, counts, flush=True)
    write(DATA / "index.jsonl", rows)
    for size in ("pilot", "smoke"):
        config = f"path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnames: [bar, badge]\n"
        if size == "smoke":
            for split in ("train", "val"):
                paths = sorted((DATA / "images" / split).glob("*.png"))
                (DATA / (split + ".txt")).write_text(
                    "".join(str(p) + "\n" for p in paths[:: len(paths) // 32][:32]),
                    encoding="utf8",
                )
                config = config.replace("images/" + split, split + ".txt")
        (DATA / (size + ".yaml")).write_text(config, encoding="utf8")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    prepare()
