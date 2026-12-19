"""Build a deterministic development sample, never a held-out test."""

import json
from pathlib import Path

RUNS = Path(__file__).resolve().parents[1] / "runs"
OUT = RUNS / "m6"
DEV = (
    "4ba0fda6",
    "142cdf7a",
    "2754012d",
    "be415e80",
    "bdcb24ef",
    "5b9a309b",
    "0cb924fe",
    "042dbcbf",
)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def records(game):
    return [
        r
        for r in read(RUNS / game / "events.jsonl")
        if r.get("native_image") and r["state"]["screen"] == "in_game"
    ]


def choose(rows):
    def density(r):
        return len(r["state"]["enemies"]) + len(r["state"]["allies"])

    clips = [
        i
        for i in range(len(rows) - 9)
        if rows[i + 9]["frame_id"] == rows[i]["frame_id"] + 9
    ]
    start = max(clips, key=lambda i: sum(map(density, rows[i : i + 10])))
    selected = list(range(start, start + 10))
    for i in range(15):
        target = (i + 0.5) * len(rows) / 15
        candidates = [
            j for j in range(len(rows)) if min(abs(j - k) for k in selected) >= 4
        ]
        selected.append(
            min(
                candidates, key=lambda j: abs(j - target) - min(5, density(rows[j])) * 2
            )
        )
    return [
        {"frame_id": rows[j]["frame_id"], "clip": n < 10}
        for n, j in enumerate(selected)
    ]


def sample():
    result = []
    for suffix in DEV:
        (game,) = RUNS.glob("20*-" + suffix)
        for item in choose(records(game.name)):
            result.append(dict(id=len(result), game=game.name, **item))
    write(OUT / "sample.jsonl", result)
    print(len(result), "development frames")


if __name__ == "__main__":
    sample()
