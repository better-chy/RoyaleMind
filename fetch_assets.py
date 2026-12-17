"""Windows prefetch for the pinned CRBAB wheel. No ADB server or device access."""
import ast
import hashlib
import os
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor" / "crbab"
SCRCPY_DIR = ROOT / "vendor" / "scrcpy"
SCRCPY_SERVER_NAME = "scrcpy-server-v5.1"
SCRCPY_SERVER_URL = (
    "https://github.com/Genymobile/scrcpy/releases/download/v5.1/scrcpy-server-v5.1"
)
SCRCPY_SERVER_SHA256 = "7adb82c9634e015df3b34d7eef44a2a0fde4cd2a5d302a886e438e47f15c1739"


def manifest():
    ref = (ROOT / "engine.lock").read_text().strip()
    def git(*args):
        return subprocess.check_output(["git", "-C", VENDOR, *args])
    if git("rev-parse", "HEAD").decode().strip() != ref:
        raise RuntimeError("Unexpected CRBAB commit")
    # Read literals from the pinned commit without running the package installer.
    tree = ast.parse(git("show", f"{ref}:clashroyalebuildabot/install.py").decode())
    entries = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Name) and target.id in {
                "MODEL_FILES", "MODELS_REPO", "MODELS_REVISION", "ADB_VERSION", "ADB_ZIPS"
            }:
                entries[target.id] = ast.literal_eval(node.value)
    return entries


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, dest, expected):
    if dest.exists():
        if digest(dest) != expected:
            raise RuntimeError(f"Refusing to overwrite mismatched file: {dest}")
        print("Verified", dest.name, flush=True)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / dest.name
        subprocess.run(["curl.exe", "--proto", "=https", "-fsSL", "--retry", "3",
                        "--max-time", "180", "-o", part, url], check=True)
        if digest(part) != expected:
            raise RuntimeError(f"SHA-256 mismatch: {dest.name}")
        part.rename(dest)
        print("Downloaded and verified", dest.name, flush=True)


def main():
    cfg = manifest()
    base = Path(os.environ["LOCALAPPDATA"]) / "ClashRoyaleBuildABot"
    models = base / "models"
    models.mkdir(parents=True, exist_ok=True)
    prefix = f"https://huggingface.co/{cfg['MODELS_REPO']}/resolve/{cfg['MODELS_REVISION']}"
    def model(name):
        fetch(f"{prefix}/{name}", models / name, cfg["MODEL_FILES"][name])
    def adb():
        if (base / "platform-tools").exists():
            print("Keeping existing platform-tools. Verify via doctor.", flush=True)
            return
        platform, expected = cfg["ADB_ZIPS"]["win32"]
        name = f"platform-tools_r{cfg['ADB_VERSION']}-{platform}.zip"
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            archive = Path(tmp) / name
            fetch(f"https://dl.google.com/android/repository/{name}", archive, expected)
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
            (Path(tmp) / "platform-tools").rename(base / "platform-tools")
    def scrcpy_server():
        SCRCPY_DIR.mkdir(parents=True, exist_ok=True)
        fetch(SCRCPY_SERVER_URL, SCRCPY_DIR / SCRCPY_SERVER_NAME, SCRCPY_SERVER_SHA256)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(adb), pool.submit(scrcpy_server)] + [
            pool.submit(model, name) for name in cfg["MODEL_FILES"]
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
