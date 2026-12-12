import re

import cv2
import numpy as np

from ...common.visual import TextHit
from .overworld_navigation import template
from .overworld_progress import loot_rows

# The anchored "获得道具" label sits above the first reward (including coins).
PICKUPS = (0, 448, 420, 345)


def pickup_text(result, *, continuation=False, crop=None):
    header_y = None
    lines = []
    for name, score, box in zip(result["texts"], result["scores"], result["boxes"]):
        points = np.asarray(box)
        x, y = points.mean(axis=0)
        heading = re.search(r"获[得取](?:的)?(?:道具|物品)", name)
        if x < 85 and y < 62 and score >= 0.76 and (heading or name.endswith("得道具")):
            header_y = y
        elif points[:, 0].min() >= 42 and x < 365:
            if crop is not None and re.search(r"[×xX＊*]\s*\d+\s*$", name):
                # Red enemy direction markers can cover just the last digit
                # (48 → 4). Keep the name until an unobscured line arrives.
                end = int(points[:, 0].max())
                row = crop[max(0, int(y) - 13) : int(y) + 14, max(0, end - 14) : end + 22]
                if row.size:
                    b, g, r = cv2.split(row.astype(np.int16))
                    pink = (r > 177) & (g > 75) & (r - g > 27) & (b - g > 2) & (r - b > 5)
                    if pink.sum() > 42:
                        name = re.sub(r"([×xX＊*])\s*\d+\s*$", r"\1?", name)
            lines.append(TextHit(name, score, x / 1920, y / 1080, 0, 0))
    if header_y is None and not continuation:
        return None
    rows = loot_rows([h for h in lines if h.y * 1080 > (header_y or 0) + 12])
    # The title fades earlier than the remaining item rows. A continuation
    # still needs an explicit quantity, so unrelated HUD captions cannot extend it.
    if header_y is None and not any(count is not None for _, count in rows):
        return None
    return rows


def loot_heading(crop):
    title = (np.min(crop[:42, 12:110], axis=2) > 168).astype(np.uint8) * 255
    score = cv2.matchTemplate(title, template("loot_heading"), cv2.TM_CCOEFF_NORMED)
    return cv2.minMaxLoc(score)[1] >= 0.40


async def read_pickup_rows(crop, captured_at, last_receipt_at, read_pixels):
    """Return visible rows, an empty feed, or None during a brief flicker."""
    elapsed = captured_at - last_receipt_at
    if loot_heading(crop) or elapsed <= 3:
        rows = pickup_text(await read_pixels(crop), continuation=True, crop=crop)
        if rows:
            return rows
    return None if elapsed < 1.3 else []
