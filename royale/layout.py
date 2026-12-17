"""Screen layout profiles and bidirectional tile/pixel coordinate transforms.

Keep all HUD box calibration and arena geometry in one place so perception
(UnitDetector / TowerHPReader / ScreenDetector) and future M2 touch execution
always share the exact same coordinate frame without secondary image scaling.
"""
from dataclasses import dataclass

from clashroyalebuildabot.constants import device_screen as ds
from clashroyalebuildabot.constants import screenshot as sc

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class LayoutProfile:
    name: str
    display_size: tuple[int, int]
    screenshot_size: tuple[int, int]
    timer_box: Box
    princess_tower_boxes: dict[str, Box]
    king_tower_boxes: dict[str, Box]
    unit_view_box: Box
    # Arena checkerboard bounds in 368x652 screenshot coordinates:
    # x spans 18 tiles (left..right), y spans 32 tiles (top..bottom).
    arena_left: float
    arena_right: float
    arena_top: float
    arena_bottom: float
    # Observed private-server tower levels beyond upstream game_data (max 15).
    # Only record empirically verified full-HP values; never guess unknown levels.
    extra_princess_hp_to_level: dict[int, int]
    extra_king_hp_by_level: dict[int, int]
    princess_hp_cap: float
    king_hp_cap: float
    next_card_box: Box = sc.NEXT_CARD_BOX

    @property
    def tower_boxes(self) -> dict[str, Box]:
        return {**self.princess_tower_boxes, **self.king_tower_boxes}

    @property
    def tile_width_ss(self) -> float:
        return (self.arena_right - self.arena_left) / ds.N_WIDE_TILES

    @property
    def tile_height_ss(self) -> float:
        return (self.arena_bottom - self.arena_top) / 32.0

    def tile_to_screenshot_xy(self, tile_x: float, tile_y: float) -> tuple[float, float]:
        """Center of tile (tile_x, tile_y) in 368x652 screenshot pixels.

        Tiles count from bottom-left: tile_x in [0, 17], tile_y in [0, 31].
        """
        sx = self.arena_left + (tile_x + 0.5) * self.tile_width_ss
        sy = self.arena_bottom - (tile_y + 0.5) * self.tile_height_ss
        return sx, sy

    def screenshot_xy_to_tile(self, sx: float, sy: float) -> tuple[float, float]:
        """Inverse of tile_to_screenshot_xy: continuous (tile_x, tile_y)."""
        tile_x = (sx - self.arena_left) / self.tile_width_ss - 0.5
        tile_y = (self.arena_bottom - sy) / self.tile_height_ss - 0.5
        return tile_x, tile_y

    def tile_to_device_xy(self, tile_x: float, tile_y: float) -> tuple[float, float]:
        """Center of tile (tile_x, tile_y) in device pixels (e.g., 720x1280)."""
        sx, sy = self.tile_to_screenshot_xy(tile_x, tile_y)
        scale_x = self.display_size[0] / self.screenshot_size[0]
        scale_y = self.display_size[1] / self.screenshot_size[1]
        return sx * scale_x, sy * scale_y

    def device_xy_to_tile(self, dx: float, dy: float) -> tuple[float, float]:
        """Inverse of tile_to_device_xy: continuous (tile_x, tile_y)."""
        scale_x = self.screenshot_size[0] / self.display_size[0]
        scale_y = self.screenshot_size[1] / self.display_size[1]
        return self.screenshot_xy_to_tile(dx * scale_x, dy * scale_y)


def _shift_y(box: Box, dy: int) -> Box:
    x1, y1, x2, y2 = box
    return (x1, y1 + dy, x2, y2 + dy)


# Upstream CRBAB 2.0.0 calibration (Android 14/15 AVD with ~31px top status bar).
UPSTREAM_AVD = LayoutProfile(
    name="upstream",
    display_size=(ds.DISPLAY_WIDTH, ds.DISPLAY_HEIGHT),
    screenshot_size=(sc.SCREENSHOT_WIDTH, sc.SCREENSHOT_HEIGHT),
    timer_box=sc.TIMER_BOX,
    princess_tower_boxes=dict(sc.PRINCESS_TOWER_BOXES),
    king_tower_boxes=dict(sc.KING_TOWER_BOXES),
    unit_view_box=sc.UNIT_VIEW_BOX,
    arena_left=33.5,
    arena_right=333.1,
    arena_top=79.3,
    arena_bottom=506.9,
    extra_princess_hp_to_level={},
    extra_king_hp_by_level={},
    princess_hp_cap=4424.0,
    king_hp_cap=7032.0,
)

# MuMu Android 12 full-screen 720x1280 (no top status bar; measured on
# Null's Royale 16.635.1 session runs/20261216T111802Z-08a1f556).
MUMU_FULLSCREEN = LayoutProfile(
    name="mumu",
    next_card_box=(20, 610, 48, 645),
    display_size=(ds.DISPLAY_WIDTH, ds.DISPLAY_HEIGHT),
    screenshot_size=(sc.SCREENSHOT_WIDTH, sc.SCREENSHOT_HEIGHT),
    timer_box=_shift_y(sc.TIMER_BOX, -31),  # (304, 0, 368, 37)
    princess_tower_boxes={
        "left_enemy_princess": _shift_y(sc.PRINCESS_TOWER_BOXES["left_enemy_princess"], -28),
        "right_enemy_princess": _shift_y(sc.PRINCESS_TOWER_BOXES["right_enemy_princess"], -28),
        "left_ally_princess": _shift_y(sc.PRINCESS_TOWER_BOXES["left_ally_princess"], -8),
        "right_ally_princess": _shift_y(sc.PRINCESS_TOWER_BOXES["right_ally_princess"], -8),
    },
    king_tower_boxes={
        "enemy_king": _shift_y(sc.KING_TOWER_BOXES["enemy_king"], -28),
        "ally_king": _shift_y(sc.KING_TOWER_BOXES["ally_king"], -6),
    },
    # Exact 352x480 crop shifted up by 13px to match river center y=280.0 vs upstream 293.1.
    unit_view_box=_shift_y(sc.UNIT_VIEW_BOX, -13),  # (8, 20, 360, 500)
    arena_left=27.0,
    arena_right=341.0,
    arena_top=50.0,
    arena_bottom=500.0,
    # Null's Royale 16.635.1: Princess 4858 (08a1f556), King 7728
    # (43961c44, game 3, frame 2746). Only fill missing King readings.
    extra_princess_hp_to_level={4858: 16},
    extra_king_hp_by_level={16: 7728},
    princess_hp_cap=4858.0,
    king_hp_cap=8500.0,
)

PROFILES: dict[str, LayoutProfile] = {
    UPSTREAM_AVD.name: UPSTREAM_AVD,
    MUMU_FULLSCREEN.name: MUMU_FULLSCREEN,
}


def get_profile(name: str) -> LayoutProfile:
    try:
        return PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown layout profile {name!r}; expected one of {sorted(PROFILES)}") from exc
