from __future__ import annotations

import cv2
import numpy as np

from .vision import _scene_template, patrol_speed_kmh


def dashboard_kmh(pixels, band: str) -> int | None:
    if band not in ("20+", "unknown"):
        return patrol_speed_kmh(pixels, band)
    gray = cv2.cvtColor(pixels[944:998, 900:997], cv2.COLOR_BGR2GRAY)
    ink = (gray >= 213).astype(np.uint8)
    components = cv2.connectedComponentsWithStats(ink)[2][1:]
    templates = np.split(_scene_template("police_speed_unit_digits.png") > 0, 10, axis=1)
    values = {}
    for x, y, width, height, area in components:
        if not (4 <= width <= 35 and 24 <= height <= 47 and area >= 65):
            continue
        column = 0 if x < 30 else 1 if x < 64 else 2
        glyph = (
            cv2.resize(
                ink[y : y + height, x : x + width].astype(np.float32),
                (13, 21),
                interpolation=cv2.INTER_AREA,
            )
            >= 0.5
        )
        scores = [2 * np.count_nonzero(glyph & digit) / (glyph.sum() + digit.sum()) for digit in templates]
        best, next_best = sorted(range(10), key=scores.__getitem__, reverse=True)[:2]
        if column in values or scores[best] < 0.86 or scores[best] - scores[next_best] < 0.025:
            return None
        values[column] = best
    if sorted(values) not in ([1, 2], [0, 1, 2]):
        return None
    speed = sum(value * 10 ** (2 - column) for column, value in values.items())
    return speed if speed >= 20 else None
