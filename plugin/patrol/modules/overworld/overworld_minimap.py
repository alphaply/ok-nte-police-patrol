from functools import lru_cache

import cv2
import numpy as np

from .overworld_navigation import template


def street_detail(gray):
    pixels = gray.astype(np.float32)
    return pixels - cv2.GaussianBlur(pixels, (0, 0), 3.2)


@lru_cache(maxsize=1)
def atlas_detail():
    streets = street_detail(template("walk_atlas"))
    return cv2.copyMakeBorder(streets, 38, 38, 38, 38, cv2.BORDER_CONSTANT)


_Y, _X = np.ogrid[-38:38, -38:38]
_RADIUS = _X**2 + _Y**2
_RING = (_RADIUS > 8**2) & (_RADIUS < 36**2)


def minimap_position(tile):
    # The character and camera cone, custom pins and coloured UI cover parts
    # of the road. The remaining low-contrast geometry stays north-up.
    icons = (np.max(tile, axis=2) > 62) | (np.ptp(tile, axis=2) > 15)
    hidden = cv2.dilate(icons.astype(np.uint8), np.ones((3, 3), np.uint8))
    mask = (_RING & (hidden == 0)).astype(np.uint8)
    if mask.sum() < 650:
        return None
    detail = street_detail(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY))
    if np.linalg.norm(detail[mask != 0]) < 45:
        return None
    scores = cv2.matchTemplate(atlas_detail(), detail, cv2.TM_CCORR_NORMED, mask=mask)
    np.nan_to_num(scores, copy=False, nan=-1, posinf=-1, neginf=-1)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < 0.50:
        return None
    cv2.circle(scores, (x, y), 6, -1, -1)
    if best - cv2.minMaxLoc(scores)[1] < 0.08:
        return None
    width = scores.shape[1] - 1
    return x / width, y / width
