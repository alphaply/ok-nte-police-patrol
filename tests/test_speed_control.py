from pathlib import Path

import cv2
import numpy as np
import pytest

from plugin.patrol.modules.overworld_v2.speed_control import (
    dashboard_kmh,
)
from plugin.patrol.modules.overworld_v2.vision import _scene_template, stopped_police_meter


def test_stopped_meter_reads_three_zeros_over_the_west_road_flowers():
    crop = Path(__file__).parent / "fixtures/overworld_v2/west_row_zero_meter.png"
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[944:998, 900:1040] = cv2.imdecode(np.frombuffer(crop.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert stopped_police_meter(frame)


def test_plate_over_the_digits_requires_neutral_and_three_visible_zero_bases():
    crop = Path(__file__).parent / "fixtures/overworld_v2/plate_over_zero_meter.png"
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[940:1005, 836:1040] = cv2.imdecode(np.frombuffer(crop.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert stopped_police_meter(frame)
    missing_digit = frame.copy()
    missing_digit[970:990, 969:990] = 0
    assert not stopped_police_meter(missing_digit)
    frame[950:998, 837:890] = 0
    assert not stopped_police_meter(frame)


@pytest.mark.parametrize("digits", [(7, 1), (2, 7), (1, 0, 6)])
def test_dashboard_distinguishes_exact_speeds_in_the_high_band(digits):
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    glyphs = np.split(_scene_template("police_speed_unit_digits.png"), 10, axis=1)
    positions = [908, 936, 966][-len(digits) :]
    for left, digit in zip(positions, digits):
        glyph = cv2.resize(glyphs[digit], (24, 36), interpolation=cv2.INTER_NEAREST) > 0
        frame[950:986, left : left + 24][glyph] = 255

    assert dashboard_kmh(frame, "20+") == int("".join(map(str, digits)))
