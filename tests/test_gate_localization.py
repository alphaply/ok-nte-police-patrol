from pathlib import Path

import cv2
import numpy as np
import pytest

from plugin.patrol.modules.overworld_v2.vision import gate_minimap_translation, moving_gate_position


def test_two_icons_calibrate_high_speed_zoom_in_manual_drive():
    mini = cv2.imread(str(Path(__file__).parent / "fixtures/overworld_v2/gate_moving_minimap.png"))
    frame = np.zeros((226, 244, 3), np.uint8)
    frame[50:226, 68:244] = mini
    # Flag at (-33, +52), gate at (+12, -43), equivalent to about 177 px per map unit.
    assert moving_gate_position(frame) == pytest.approx((0.459, 1.249), abs=0.005)
    frame[50:226, 68:244] = cv2.flip(mini, 1)
    assert moving_gate_position(frame) is None


def test_registration_agrees_with_two_parked_world_map_positions():
    fixtures = Path(__file__).parent / "fixtures" / "overworld_v2"
    west, east = (
        cv2.imread(str(fixtures / f"gate_road_texture_{side}.png"), cv2.IMREAD_GRAYSCALE)
        for side in ("west", "east")
    )
    # World maps read just before these two game frames at zero speed.
    delta = (0.51113262 - 0.50145208, 1.03388190 - 1.01936108)
    assert gate_minimap_translation(west, east) == pytest.approx(delta, abs=1 / 230)
    assert gate_minimap_translation(east, west) == pytest.approx(tuple(-v for v in delta), abs=1 / 230)
    assert gate_minimap_translation(east, east) == pytest.approx((0.0, 0.0), abs=1e-5)


def test_registration_rejects_static_hud_without_visible_road():
    blank = np.full((176, 176), 18, np.uint8)
    cv2.circle(blank, (88, 88), 72, 240, 2)
    cv2.circle(blank, (88, 88), 7, 220, -1)
    assert gate_minimap_translation(blank, blank) is None
