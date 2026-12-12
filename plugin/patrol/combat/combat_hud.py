import cv2
import numpy as np

SLOT_Y = (247, 380, 513, 646)
_YY, _XX = np.mgrid[:111, :111]
_RADIUS = np.hypot(_XX - 55, _YY - 55)
ACTIVE_MASK = (_RADIUS > 27) & (_RADIUS < 43) & (_YY > 69) & (_XX < 83)
HEALTH_MASKS = [
    (np.hypot(_XX - 55 - dx, _YY - 55 - dy) > 40)
    & (np.hypot(_XX - 55 - dx, _YY - 55 - dy) < 48)
    & (_YY > 55 + dy)
    & (_XX < 65 + dx)
    for dx in (-6, 0, 6)
    for dy in (-6, 0, 6)
]


def portrait_state(pixels):
    return portrait_tiles([pixels[y - 55 : y + 56, 1740:1851] for y in SLOT_Y])


def portrait_tiles(crops):
    """The active portrait has a pink crescent inside the separate white HP arc."""
    active, health, tinted_health = [], [], []
    for crop in crops:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pink = (hsv[:, :, 0] >= 145) & (hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 100)
        # Benched portraits are dimmed during another character's animation.
        # Their HP arc remains visible at lower brightness; treating only pure
        # white pixels as health falsely reported full-health teammates as dead.
        white = (hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 150)
        tinted = (hsv[:, :, 1] < 160) & (hsv[:, :, 2] > 115)
        active.append(float(pink[ACTIVE_MASK].mean()))
        # Combat animations shift/enlarge portraits by several pixels. A fixed
        # ring center falsely marked a full-health teammate as down in live play.
        health.append(max(float(white[mask].mean()) for mask in HEALTH_MASKS))
        tinted_health.append(max(float(tinted[mask].mean()) for mask in HEALTH_MASKS))
    order = sorted(range(4), key=lambda i: active[i], reverse=True)
    best, second = order[:2]
    selected = best + 1 if active[best] >= 0.12 and active[best] - active[second] >= 0.08 else None
    # A missing arc can mean either a fallen or critically injured party member.
    # Callers must confirm it across frames and must not act during HUD fades.
    # Some ultimate overlays tint living teammates' entire HP arc. A substantial
    # colored arc is ambiguous, not confirmation of death or permission to switch.
    usable = tuple(
        True if value >= 0.18 else False if value < 0.08 and tinted < 0.34 else None
        for value, tinted in zip(health, tinted_health)
    )
    return selected, usable, tuple(round(value, 4) for value in active)


def _red_hp_pixels(hsv):
    h, s, v = cv2.split(hsv)
    return ((h < 8) | (h > 173)) & (s > 160) & (v > 180)


def red_health_bar(crop):
    """Look for the red fill at the HP bar's left edge, even with only a few pixels of life."""
    red = _red_hp_pixels(cv2.cvtColor(crop[:22, :26], cv2.COLOR_BGR2HSV))
    line = (red[11:16].sum(axis=0) >= 4) & ~red[6] & ~red[20]
    # A scene-wide red damage flash lacks the two dark edges of the HUD line.
    return any(line[start : start + 4].all() for start in range(8, 15))


def bar_health(crop):
    """Measure the white HP bar, excluding numeric text. Mid-bar occlusion is explicit."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 205)) | _red_hp_pixels(hsv)
    columns = white[11:16].mean(axis=0) >= 0.8
    starts = np.flatnonzero(np.diff(np.r_[False, columns, False].astype(np.int8)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[False, columns, False].astype(np.int8)) == -1)
    spans = [(a, b) for a, b in zip(starts, ends) if b - a >= 8]
    left = next(((a, b) for a, b in spans if a <= 14), None)
    if left is None:
        return None, False
    right = [b for a, b in spans if a >= 200 and b > 218]
    if right:
        return min(1.0, max(0.0, (max(right) - 10) / 291)), False
    if left[1] < 99:
        return max(0.0, (left[1] - 10) / 291), False
    # Numbers cover the center of this HUD. Slow, shared-frame OCR can refine
    # the fraction without blocking new frames or ordinary attacks.
    return 0.5, True
