import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ..assets_io import read_image
from ..errors import TaskError


@lru_cache(maxsize=8)
def landmark_template(kind):
    assets = Path(__file__).resolve().parents[1] / "assets"
    filename = {
        "camp": "overworld_mid_gate_mark",
        "occupied_phone": "overworld_occupied_phone",
        "phone": "overworld_phone_icon",
    }[kind]
    return read_image(str(assets / (filename + ".png")))


def selected_camp_icon(pixels):
    # The white selection ring changes the pixels around the glyph.
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    icon = cv2.cvtColor(landmark_template("camp"), cv2.COLOR_BGR2GRAY)
    for inset in (8, 10):
        glyph = icon[inset:-inset, inset:-inset]
        scores = cv2.matchTemplate(gray, glyph, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, (x, y) = cv2.minMaxLoc(scores)
        if confidence >= 0.96:
            return x + glyph.shape[1] // 2, y + glyph.shape[0] // 2


def _red_ring_mask(image) -> np.ndarray:
    b, g, r = image[..., 0].astype(np.int16), image[..., 1].astype(np.int16), image[..., 2].astype(np.int16)
    return ((r >= 150) & (r - g >= 55) & (r - b >= 55)).astype(np.float32)


def visible_phone_beside_player(patch):
    from ..modules.overworld.overworld_patrol import arrow

    if arrow(patch, (32, 32)) is None:
        return None
    phone = landmark_template("phone")
    _, roof, _, roof_at = cv2.minMaxLoc(cv2.matchTemplate(patch, phone[:17, :18], cv2.TM_CCOEFF_NORMED))
    _, side, _, side_at = cv2.minMaxLoc(cv2.matchTemplate(patch, phone[:24, :15], cv2.TM_CCOEFF_NORMED))
    if roof >= 0.95 and side >= 0.91 and math.dist(roof_at, side_at) <= 1:
        # The arrow covers the centre of the booth. Its visible roof still
        # belongs to the official POI and is outside the player's hit area.
        return roof_at[0] + 9, roof_at[1] + 8

    # Rotation-invariant fallback when the player arrow or quest guidance line
    # covers the top-left glyph corner but leaves the outer booth ring clear.
    occ = landmark_template("occupied_phone")
    scores = cv2.matchTemplate(_red_ring_mask(patch), _red_ring_mask(occ), cv2.TM_CCORR_NORMED)
    _, score, _, (lx, ly) = cv2.minMaxLoc(scores)
    h, w = occ.shape[:2]
    if score < 0.72 or ly + h > patch.shape[0] or lx + w > patch.shape[1]:
        return None
    sub = patch[ly : ly + h, lx : lx + w]
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[:h, :w]
    ang = (np.degrees(np.arctan2(yy - cy, xx - cx)) + 360) % 360
    sred = _red_ring_mask(sub) > 0.5
    octs = [int((sred & (ang >= i * 45) & (ang < (i + 1) * 45)).sum()) for i in range(8)]
    if sum(count >= 10 for count in octs) < 6:
        return None
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    bright_inner = int(
        ((hsv[..., 1] < 60) & (hsv[..., 2] > 180) & (np.hypot(xx - cx, yy - cy) <= 13)).sum()
    )
    if bright_inner < 15:
        return None
    return lx + cx, ly + cy


def landmark_icon(pixels, projected, kind):
    x, y = (round(float(value)) for value in projected)
    candidates = (kind, "occupied_phone") if kind == "phone" else (kind,)
    patch = pixels[y - 32 : y + 33, x - 32 : x + 33]
    if patch.shape[:2] != (65, 65):
        return None
    for candidate in candidates:
        icon = landmark_template(candidate)
        scores = cv2.matchTemplate(patch, icon, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, (dx, dy) = cv2.minMaxLoc(scores)
        minimum = 0.95 if candidate == "occupied_phone" else 0.86 if candidate == "camp" else 0.89
        if confidence < minimum:
            if candidate == "phone":
                # Inactive booths have the same telephone glyph on a grey ring.
                scores = cv2.matchTemplate(
                    cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY),
                    cv2.TM_CCOEFF_NORMED,
                )
                _, confidence, _, (dx, dy) = cv2.minMaxLoc(scores)
                if confidence < 0.92:
                    continue
            else:
                continue
        return x - 32 + dx + icon.shape[1] // 2, y - 32 + dy + icon.shape[0] // 2
    if kind == "camp":
        selected = selected_camp_icon(patch)
        if selected is not None:
            return x - 32 + selected[0], y - 32 + selected[1]
    if kind == "phone":
        part = visible_phone_beside_player(patch)
        if part is not None:
            return x - 32 + part[0], y - 32 + part[1]
    return None


async def cancel_pin_editor(game):
    title = (0.28, 0.12, 0.45, 0.26)
    if not await game.find("创建图钉", title, contains=True, fresh=True):
        return False
    for region in ((0.91, 0, 0.09, 0.075), (0.22, 0.66, 0.27, 0.18)):
        cancel = await game.find("取消", region, fresh=True)
        if cancel:
            await game.tap(cancel.x, cancel.y, settle=0.4)
            if not await game.find("创建图钉", title, contains=True, fresh=True):
                return True
    if await game.find("创建图钉", title, contains=True, fresh=True):
        raise TaskError("safe_map_modal", "图钉窗口仍在等待取消，已停止操作")
    return True


async def tap_landmark(game, point, kind, *, settle=0.8):
    from ..modules.overworld.overworld_navigation import reference

    if await cancel_pin_editor(game):
        # Closing a dialog can move the map; discard the previous fix.
        return False
    # The dialog OCR can outlast a map pan. Recheck the actual click pixel
    # after OCR so a formerly visible POI cannot turn into an empty-map click.
    live = landmark_icon(reference(await game.frame(fresh=True)), point, kind)
    if live is None or math.dist(live, point) > 2:
        return False
    await game.tap(live[0] / 1920, live[1] / 1080, settle=settle)
    return True
