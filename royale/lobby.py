"""Read-only second opinion for Null's English lobby. Never feeds the policy."""
from dataclasses import replace

import cv2
from clashroyalebuildabot import ScreenName


TABS = {"shop_tab", "battle_tab", "cards_tab", "clan_tab", "season_tab"}
SHIFTS = (-24, 16)  # Vertical translations of the 368 x 652 inference copy.


def review(image, state, detector):
    if detector is None or state is None or state.screen != ScreenName.UNKNOWN:
        return state
    names = {b.name for b in state.buttons}
    if not {"battle_tab", "shop_tab"} <= names <= TABS:
        return state
    height, width = image.shape[:2]
    if (width, height) != (368, 652):
        return state
    candidates = []
    for dy in SHIFTS:
        padded = cv2.copyMakeBorder(image, max(dy, 0), max(-dy, 0), 0, 0,
                                    cv2.BORDER_REPLICATE)
        start = max(-dy, 0)
        buttons = detector.run(padded[start:start + height])
        if any(b.name not in TABS and b.name != "battle" for b in buttons):
            return state
        found = [b for b in buttons if b.name == "battle"]
        if len(found) != 1:
            return state
        b = replace(found[0], y=found[0].y - dy / height)
        if not (0.4 <= b.x <= 0.6 and 0.65 <= b.y <= 0.87 and 0.20 <= b.width <= 0.50):
            return state
        candidates.append(b)
    a, b = candidates
    if abs(a.x - b.x) > 0.02 or abs(a.y - b.y) > 0.02:
        return state
    conservative = min(candidates, key=lambda button: button.conf)
    return replace(state, screen=ScreenName.LOBBY, buttons=[*state.buttons, conservative])
