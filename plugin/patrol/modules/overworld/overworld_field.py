import cv2
import numpy as np

from ...combat.combat_hud import bar_health, portrait_state


def field_hud(pixels):
    active, usable, scores = portrait_state(pixels)
    # Two pink portraits can obscure which character is selected after dismounting.
    party_visible = active is not None or (all(slot is True for slot in usable) and max(scores) >= 0.12)
    return party_visible and (bar_health(pixels[1003:1030, 805:1120])[0] or 0) > 0


_Y, _X = np.ogrid[-38:38, -38:38]
_RADIUS = np.hypot(_Y, _X)
_CONE_RING = (_RADIUS >= 10) & (_RADIUS <= 24)
_CONE_DIRECTIONS = np.exp(1j * np.arctan2(_X, -_Y))[_CONE_RING]


def minimap(pixels):
    return cv2.resize(pixels[62:214, 80:232], (76, 76), interpolation=cv2.INTER_AREA)


def cone_ring(mini):
    return cv2.cvtColor(mini, cv2.COLOR_BGR2GRAY)[_CONE_RING].astype(np.int16)


def cone_bearing(ring, background):
    # The camera cone brightens a sector around the stationary yellow avatar.
    # Subtract the same map's darkest observed layer to remove roads and pins.
    light = np.clip(ring - background - 5, 0, 43)
    weight = light.sum()
    vector = light @ _CONE_DIRECTIONS
    if weight < 520 or abs(vector) < 0.56 * weight:
        return None
    return float(np.degrees(np.angle(vector)))
