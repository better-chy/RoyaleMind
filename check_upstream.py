"""Test selected CRBAB components against the installed wheel and its verified models."""
from pathlib import Path
import sys

import pytest


def main():
    root = Path(__file__).resolve().parent / "vendor" / "crbab"
    # CRBAB imports tests.conftest. Keep the installed package ahead of the
    # source tree so model paths resolve under LOCALAPPDATA.
    sys.path.append(str(root))
    names = (
        "dependency_smoke", "card_detector", "screen_detector", "button_detector",
        "timer_reader", "tower_hp_reader", "elixir_reader", "state_reader",
        "plays", "bot_screens", "unit_tracker", "jpeg_screen", "valid_tiles",
        "visualizer",
    )
    files = [str(root / "tests" / f"test_{name}.py") for name in names]
    return pytest.main(["-q", "-c", str(root / "pyproject.toml"), *files])


if __name__ == "__main__":
    raise SystemExit(main())
