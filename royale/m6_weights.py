"""Verified Ultralytics v8.4.0 release assets for offline M6 experiments."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

WEIGHTS = Path(__file__).resolve().parents[1] / "runs/m6/weights"
HASHES = {
    "yolo11s.pt": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
}


def weight(name, fetch=False):
    path = WEIGHTS / name
    if fetch and not path.exists():
        WEIGHTS.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/" + name
        with urlopen(url, timeout=60) as response:
            data = response.read(25_000_000)
        if sha256(data).hexdigest() != HASHES[name]:
            raise ValueError(name)
        path.write_bytes(data)
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError(name)
    return path


if __name__ == "__main__":
    for filename in HASHES:
        print(weight(filename, fetch=True), flush=True)
