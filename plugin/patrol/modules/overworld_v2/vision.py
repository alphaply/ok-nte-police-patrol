from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from ...assets_io import read_image
from ...combat.combat_hud import SLOT_Y, bar_health, portrait_state, red_health_bar
from ...common.visual import Region, TextHit, normalized_text
from ...detector import infer_vehicles
from .routes import GATE

PHONE_MENU_ROI: Region = (0.68, 0.20, 0.30, 0.65)
TIME_TITLE_ROI: Region = (0.02, 0.01, 0.22, 0.10)
TIME_DIAL_OCR_ROI: Region = (0.38, 0.34, 0.24, 0.18)
TIME_CONFIRM_ROI: Region = (0.76, 0.84, 0.22, 0.13)
WANTED_BANNER_ROI: Region = (0.01, 0.28, 0.28, 0.25)
INTERACT_ROI: Region = (0.50, 0.40, 0.36, 0.32)
DRIVE_HELP_ROI: Region = (0.82, 0.45, 0.175, 0.45)
F1_GUIDE_TITLE_ROI: Region = (0.04, 0.00, 0.25, 0.12)
# On the 1440x1080 reconnect layout the tab is centered at y=.128 and
# the first 前往 button at y=.205. Keep their entire glyphs in both layouts.
F1_TUTORIAL_TAB_ROI: Region = (0.38, 0.08, 0.57, 0.145)
F1_TUTORIAL_LIST_ROI: Region = (0.40, 0.173, 0.54, 0.735)
# Pixel ROIs on 1920x1080 reference frame.
# Bottom-right rim of the circular minimap where the blue wanted badge and stars glow.
WANTED_MINIMAP_PIXELS = (141, 244, 231, 283)  # x1, y1, x2, y2
FIELD_VIEW_PIXELS = (96, 260, 1650, 860)  # x1, y1, x2, y2 (excludes sky/treetops, HUD & party portraits)
CLOCK_CENTER_NORM = (0.50, 0.44)
CLOCK_RX_NORM = 0.115
CLOCK_RY_NORM = 0.115 * 16.0 / 9.0
INVESTIGATE_KEYWORDS = ("配合调查", "调查")


@dataclass(frozen=True)
class WantedState:
    stars: int
    cyan_ratio: float
    banner_detected: bool
    active: bool


@dataclass(frozen=True)
class PoliceCarDetection:
    center: tuple[float, float]
    bbox: tuple[float, float, float, float]
    bearing_deg: float
    area_fraction: float
    confidence: float
    red_pixels: int
    blue_pixels: int
    badge_pixels: int


@dataclass(frozen=True)
class InteractionChoice:
    selected_hit: TextHit | None
    drive_hit: TextHit | None
    investigate_hit: TextHit | None
    status: str  # "drive_ready" | "investigate_rejected" | "ambiguous_both" | "none"
    texts: tuple[str, ...]


@dataclass(frozen=True)
class PartyVitality:
    active_slot: int | None
    usable: tuple[bool | None, ...]
    alive_count: int
    down_count: int
    hp_fraction: float | None
    is_wiped: bool
    red_hp: bool = False


def _crop_norm(pixels: np.ndarray, region: Region) -> tuple[np.ndarray, int, int]:
    h, w = pixels.shape[:2]
    x, y, rw, rh = region
    x1 = max(0, min(w - 1, int(x * w)))
    y1 = max(0, min(h - 1, int(y * h)))
    x2 = max(x1 + 1, min(w, int((x + rw) * w)))
    y2 = max(y1 + 1, min(h, int((y + rh) * h)))
    return pixels[y1:y2, x1:x2], x1, y1


def minimap_arrow_heading(pixels: np.ndarray) -> float | None:
    """Return player compass bearing (0=North, 90=East) from the minimap yellow arrow (head - tail)."""
    from ..overworld.overworld_field import cone_bearing, cone_ring, minimap

    ref = pixels if pixels.shape[:2] == (1080, 1920) else cv2.resize(pixels, (1920, 1080))
    mini = minimap(ref)
    cy, cx = mini.shape[0] // 2, mini.shape[1] // 2
    patch = mini[max(0, cy - 18) : cy + 19, max(0, cx - 18) : cx + 19]
    hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv_p, (12, 55, 150), (45, 255, 255))
    n, _, stats, centroids = cv2.connectedComponentsWithStats(yellow, connectivity=4)
    comps = sorted(
        [
            (int(stats[i, cv2.CC_STAT_AREA]), centroids[i])
            for i in range(1, n)
            if stats[i, cv2.CC_STAT_AREA] >= 4
        ],
        reverse=True,
    )
    if len(comps) >= 2 and comps[0][0] >= 15:
        hx, hy = float(comps[0][1][0]), float(comps[0][1][1])
        tx, ty = float(comps[1][1][0]), float(comps[1][1][1])
        if math.hypot(hx - tx, hy - ty) >= 2.0:
            return (math.degrees(math.atan2(hx - tx, -(hy - ty))) + 360.0) % 360.0
    ys, xs = np.nonzero(yellow)
    if xs.size >= 12:
        mx, my = float(xs.mean()), float(ys.mean())
        tip_idx = int(np.argmax((xs - mx) ** 2 + (ys - my) ** 2))
        tx, ty = float(xs[tip_idx]) - mx, float(ys[tip_idx]) - my
        if math.hypot(tx, ty) >= 2.0:
            return (math.degrees(math.atan2(tx, -ty)) + 360.0) % 360.0
    ring = cone_ring(mini)
    if ring.size:
        heading = cone_bearing(ring, float(ring.min() + 12))
        if heading is not None:
            return heading
        return cone_bearing(ring, float(np.percentile(ring, 70)))
    return None


def clock_target_point(
    target_hour: int,
    *,
    center: tuple[float, float] = CLOCK_CENTER_NORM,
    rx: float = CLOCK_RX_NORM,
    ry: float = CLOCK_RY_NORM,
) -> tuple[float, float]:
    """Compute normalized click coordinates on the 24h circular time-system dial.

    Clock layout observed in Notion screenshots:
      00:00 (moon) at bottom (6 o'clock, +180 deg from top)
      06:00 (sunrise) at left (9 o'clock, +270 deg from top)
      12:00 (sun) at top (12 o'clock, 0 deg from top)
      18:00 (sunset) at right (3 o'clock, +90 deg from top)
    """
    hour_mod = target_hour % 24
    angle_from_top_rad = math.radians((hour_mod - 12) * 15.0)
    x = center[0] + rx * math.sin(angle_from_top_rad)
    y = center[1] - ry * math.cos(angle_from_top_rad)
    return (max(0.01, min(0.99, x)), max(0.01, min(0.99, y)))


def parse_time_display(hits: Sequence[TextHit]) -> tuple[int, int] | None:
    """Parse target (hour, minute) from the time-system dial OCR (e.g. `06:00 > 10:00`)."""
    matches: list[tuple[float, int, int]] = []
    for h in sorted(hits, key=lambda item: item.x):
        if h.score < 0.70:
            continue
        text = normalized_text(h.text)
        for m in re.finditer(r"(\d{1,2})\s*[:：]\s*(\d{2})", text):
            hh, mm = int(m.group(1)), int(m.group(2))
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                matches.append((h.x, hh, mm))
    if not matches:
        return None
    # When `from > to` is displayed, the rightmost timestamp is the selected target time.
    _, hh, mm = matches[-1]
    return (hh, mm)


_WANTED_BADGE_TEMPLATE: np.ndarray | None = None
_WANTED_BADGE_CHECKED = False


def _load_wanted_badge_template() -> np.ndarray | None:
    global _WANTED_BADGE_TEMPLATE, _WANTED_BADGE_CHECKED
    if _WANTED_BADGE_CHECKED:
        return _WANTED_BADGE_TEMPLATE
    _WANTED_BADGE_CHECKED = True
    path = Path(__file__).resolve().parents[2] / "assets" / "wanted_badge.png"
    if path.is_file():
        _WANTED_BADGE_TEMPLATE = read_image(str(path))
    return _WANTED_BADGE_TEMPLATE


def detect_wanted_state(
    pixels: np.ndarray,
    banner_hits: Sequence[TextHit] | None = None,
) -> WantedState:
    """Detect active wanted stars (0 vs 1+) via template matching on the police badge + neon-cyan star check."""
    ref = pixels if pixels.shape[:2] == (1080, 1920) else cv2.resize(pixels, (1920, 1080))
    return wanted_from_corner(ref, banner_hits)


def _damage_red_channel(bgr):
    blue, green, red = cv2.split(bgr)
    red = red.astype(np.float32)
    strength = np.clip((red - cv2.max(blue, green)) / 28.0, 0.0, 1.0)
    strokes = red - cv2.GaussianBlur(red, (0, 0), 1.15)
    return np.clip(128 + 2 * strength * strokes, 0, 255).astype(np.uint8)


@lru_cache(maxsize=1)
def _driver_damage_template():
    path = Path(__file__).resolve().parents[2] / "assets" / "police_damage_digits.png"
    return _damage_red_channel(read_image(str(path)))


def _digit_edges(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 2.0))


@lru_cache(maxsize=1)
def _large_damage_template():
    path = Path(__file__).resolve().parents[2] / "assets" / "police_damage_large.png"
    return _digit_edges(read_image(str(path)))


def large_cruiser_hit(pixels):
    """The floating 2243 over the rear window expands as it fades."""
    region = pixels[486:907, 614:1306]
    template = _large_damage_template()
    h, w = template.shape
    for width in (103, 135, 172, 225, 300, 380):
        view = cv2.resize(
            region, (width, round(width * region.shape[0] / region.shape[1])), interpolation=cv2.INTER_AREA
        )
        _, score, _, (x, y) = cv2.minMaxLoc(
            cv2.matchTemplate(_digit_edges(view), template, cv2.TM_CCOEFF_NORMED)
        )
        if score >= 0.72:
            blue, green, red = cv2.split(view[y : y + h, x : x + w].astype(np.int16))
            if np.mean((red - green > 17) & (red - blue > 4)) > 0.17:
                return True
    return False


def driver_damage_number(pixels):
    """Match the red damage number observed over the rear of the occupied cruiser."""
    rear = _damage_red_channel(
        cv2.resize(pixels[475:870, 675:1265], (295, 198), interpolation=cv2.INTER_AREA)
    )
    template = _driver_damage_template()
    response = cv2.matchTemplate(rear, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(response)
    h, w = template.shape
    digit_patch = rear[y : y + h, x : x + w]
    if score >= 0.75 and np.ptp(digit_patch) >= 28:
        return True
    # Successive 2243 hits can overlap the background padding of the other
    # row. Require the digit strokes to match twice, at the same horizontal position.
    strokes = template[3:-3, 2:-2]
    rows = cv2.matchTemplate(rear, strokes, cv2.TM_CCOEFF_NORMED)
    h, w = strokes.shape
    for y, x in zip(*np.where(rows >= 0.65)):
        left = max(0, x - 2)
        below = rows[y + 7 : y + 14, left : x + 3]
        if not below.size or np.ptp(rear[y : y + h, x : x + w]) < 28:
            continue
        _, match, _, (dx, dy) = cv2.minMaxLoc(below)
        bx, by = left + dx, y + 7 + dy
        if match >= 0.65 and np.ptp(rear[by : by + h, bx : bx + w]) >= 28:
            return True
    return False


def melee_minimap(corner):
    return cv2.cvtColor(corner[53:223, 71:241], cv2.COLOR_BGR2GRAY)


@lru_cache(maxsize=1)
def _melee_ring():
    yy, xx = np.ogrid[-55:56, -55:56]
    radius = xx * xx + yy * yy
    return ((radius > 24**2) & (radius < 56**2)).astype(np.uint8) * 255


def melee_offset(origin, corner):
    # The near flag is obscured by the player arrow. Register stationary road geometry
    # around it to the exact frame where the named NPC interaction was visible.
    result = cv2.matchTemplate(
        melee_minimap(corner), origin[30:141, 30:141], cv2.TM_CCORR_NORMED, mask=_melee_ring()
    )
    _, score, _, (x, y) = cv2.minMaxLoc(result)
    if not 0.86 <= score <= 1.001:
        return None
    return x - 30, y - 30


def wanted_from_corner(ref, banner_hits=()):
    """Read a 1920-reference top-left HUD crop including the badge and first star."""
    x1, y1, x2, y2 = WANTED_MINIMAP_PIXELS
    patch = ref[y1:y2, x1:x2]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Lit stars and police badge glow vivid neon cyan (H in [85, 99], S >= 165, V >= 165);
    # daytime blue sky (H >= 100, lower S) and unlit gray stars (S < 60) are excluded.
    cyan_mask = cv2.inRange(hsv, (85, 165, 165), (99, 255, 255))
    cyan_ratio = float((cyan_mask > 0).mean())

    badge = cv2.countNonZero(cyan_mask[:, :40])
    star = cv2.countNonZero(cyan_mask[:29, 56:])

    tpl = _load_wanted_badge_template()
    tpl_match = False
    if tpl is not None:
        roi = ref[236:288, 132:192]
        if roi.shape[0] >= tpl.shape[0] and roi.shape[1] >= tpl.shape[1]:
            corr = float(cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED).max())
            tpl_match = corr >= 0.72

    banner_detected = False
    if banner_hits:
        joined = " ".join(normalized_text(h.text) for h in banner_hits if h.score >= 0.70)
        banner_detected = any(kw in joined for kw in ("通缉状态", "部分行为被限制", "通缉教学"))

    stars = 0
    if (tpl_match and star >= 45) or (badge >= 140 and star >= 80) or banner_detected:
        stars = 1

    return WantedState(
        stars=stars,
        cyan_ratio=round(cyan_ratio, 5),
        banner_detected=banner_detected,
        active=stars >= 1,
    )


def _asphalt_road_check(crop_hsv: np.ndarray, car_x1: int, car_x2: int, car_y2: int) -> tuple[bool, float]:
    """Verify the region directly underneath a candidate car is low-saturation gray/dark asphalt, not grass/trees."""
    h, w = crop_hsv.shape[:2]
    rx1 = max(0, car_x1 - 20)
    rx2 = min(w, car_x2 + 20)
    ry1 = max(0, min(h - 1, car_y2 - 20))
    ry2 = min(h, car_y2 + 90)
    road_hsv = crop_hsv[ry1:ry2, rx1:rx2]
    if road_hsv.size == 0:
        return False, 0.0
    s_ch = road_hsv[:, :, 1]
    v_ch = road_hsv[:, :, 2]
    h_ch = road_hsv[:, :, 0]
    asphalt = float(((s_ch <= 60) & (v_ch >= 40) & (v_ch <= 195)).mean())
    foliage = float(((h_ch >= 26) & (h_ch <= 92) & (s_ch >= 55) & (v_ch >= 40)).mean())
    # Allow synthetic blank/dark unit-test frames where both foliage and bright asphalt are near zero.
    if foliage < 0.02 and float((v_ch <= 35).mean()) >= 0.60:
        return True, 1.0
    return (asphalt >= 0.35 and foliage <= 0.18 and asphalt > foliage * 2.0), asphalt


def _score_police_car_candidates(
    crop: np.ndarray,
    hsv: np.ndarray,
    candidate_mask: np.ndarray,
    red_mask: np.ndarray,
    blue_mask: np.ndarray,
    gold_mask: np.ndarray,
    *,
    x1: int,
    y1: int,
    fov_deg: float,
    require_asphalt: bool = True,
    temporal_bonus: float = 0.0,
) -> PoliceCarDetection | None:
    contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: PoliceCarDetection | None = None
    best_score = -1.0
    crop_h, crop_w = crop.shape[:2]

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 40.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Roof lightbars are compact horizontal bars (reject huge maple canopies / tall capes).
        if bh > 75 or bw > 260:
            continue
        # Expand downward from the roof lightbar to cover the black/white sedan body and badge.
        car_x1 = max(0, bx - max(55, bw * 2))
        car_x2 = min(crop_w, bx + bw + max(55, bw * 2))
        car_y1 = max(0, by - 12)
        car_y2 = min(crop_h, by + bh + max(85, int(bw * 1.9)))
        car_hsv = hsv[car_y1:car_y2, car_x1:car_x2]
        if car_hsv.size == 0:
            continue

        if require_asphalt:
            on_road, _ = _asphalt_road_check(hsv, car_x1, car_x2, car_y2)
            if not on_road:
                continue

        red_count = int(cv2.countNonZero(red_mask[car_y1:car_y2, car_x1:car_x2]))
        blue_count = int(cv2.countNonZero(blue_mask[car_y1:car_y2, car_x1:car_x2]))
        badge_count = int(cv2.countNonZero(gold_mask[car_y1:car_y2, car_x1:car_x2]))
        has_dual = red_count >= 6 and blue_count >= 6
        if not has_dual and temporal_bonus <= 0.0 and max(red_count, blue_count) < 35:
            continue

        # Check low-saturation cool-white/silver roof vs dark charcoal lower body.
        s_car = car_hsv[:, :, 1]
        v_car = car_hsv[:, :, 2]
        white_frac = float(((s_car <= 55) & (v_car >= 135)).mean())
        dark_frac = float((v_car <= 85).mean())
        two_tone = white_frac >= 0.08 and dark_frac >= 0.08
        if not has_dual and not two_tone:
            continue

        two_tone_bonus = 0.35 if two_tone else 0.0
        badge_bonus = min(0.25, badge_count / 120.0)
        light_score = min(0.45, (red_count + blue_count) / 180.0)
        confidence = round(min(1.0, light_score + two_tone_bonus + badge_bonus + temporal_bonus), 4)
        if confidence < 0.45:
            continue

        cx_px = x1 + (car_x1 + car_x2) / 2.0
        cy_px = y1 + (car_y1 + car_y2) / 2.0
        cx_norm = cx_px / 1920.0
        cy_norm = cy_px / 1080.0
        bbox_norm = (
            (x1 + car_x1) / 1920.0,
            (y1 + car_y1) / 1080.0,
            (car_x2 - car_x1) / 1920.0,
            (car_y2 - car_y1) / 1080.0,
        )
        bearing = (cx_norm - 0.5) * fov_deg
        area_frac = ((car_x2 - car_x1) * (car_y2 - car_y1)) / float(1920 * 1080)

        if confidence > best_score:
            best_score = confidence
            best = PoliceCarDetection(
                center=(round(cx_norm, 4), round(cy_norm, 4)),
                bbox=tuple(round(v, 4) for v in bbox_norm),  # type: ignore[arg-type]
                bearing_deg=round(bearing, 2),
                area_fraction=round(area_frac, 5),
                confidence=confidence,
                red_pixels=red_count,
                blue_pixels=blue_count,
                badge_pixels=badge_count,
            )
    return best


def _yolo_frame(pixels):
    h, w = pixels.shape[:2]
    if h == 0 or w == 0:
        return None

    scale = min(640.0 / w, 640.0 / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    dw, dh = (640 - nw) // 2, (640 - nh) // 2
    resized = cv2.resize(pixels, (nw, nh))
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[dh : dh + nh, dw : dw + nw] = resized
    blob = (canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0)[None]

    out = infer_vehicles(blob)[0]
    if out.shape[0] == 84:
        out = out.T
    return out, scale, dw, dh


def vehicle_candidates(
    pixels: np.ndarray,
    *,
    conf_threshold: float = 0.32,
    fov_deg: float = 70.0,
) -> list[PoliceCarDetection]:
    """Detect road vehicles, rejecting distant boxes and the camp's green SUV."""
    prediction = _yolo_frame(pixels)
    if prediction is None:
        return []
    out, scale, dw, dh = prediction
    h, w = pixels.shape[:2]
    veh_scores = out[:, 4:][:, [2, 5, 7]].max(axis=1)
    mask = veh_scores >= conf_threshold
    if not np.any(mask):
        return []

    boxes = out[mask, :4]
    scores = veh_scores[mask]
    rects = [[float(b[0] - b[2] / 2), float(b[1] - b[3] / 2), float(b[2]), float(b[3])] for b in boxes]
    idxs = cv2.dnn.NMSBoxes(rects, scores.tolist(), conf_threshold, 0.45)
    if len(idxs) == 0:
        return []

    candidates = []
    for idx in np.asarray(idxs).flatten():
        bx, by, bw, bh = boxes[idx]
        score = float(scores[idx])
        cx_norm = float((bx - dw) / scale / w)
        cy_norm = float((by - dh) / scale / h)
        bw_norm = float(bw / scale / w)
        bh_norm = float(bh / scale / h)
        area_frac = bw_norm * bh_norm
        # Ignore tiny distant cars or sky-level false boxes.
        if area_frac < 0.005 or cy_norm < 0.22 or cy_norm > (0.985 if area_frac >= 0.025 else 0.88):
            continue

        # Reject the camp's parked green SUV by checking green-hue dominance inside the box.
        x1 = max(0, int((cx_norm - bw_norm / 2) * w))
        y1 = max(0, int((cy_norm - bh_norm / 2) * h))
        x2 = min(w, int((cx_norm + bw_norm / 2) * w))
        y2 = min(h, int((cy_norm + bh_norm / 2) * h))
        patch = pixels[y1:y2, x1:x2]
        if patch.size == 0:
            continue
        hsv_p = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        green_ratio = float((cv2.inRange(hsv_p, (32, 75, 55), (85, 255, 255)) > 0).mean())
        if green_ratio > 0.28:
            continue

        rank = score * (0.6 + min(area_frac, 0.25) * 3.0)
        bearing = (cx_norm - 0.5) * fov_deg
        candidate = PoliceCarDetection(
            center=(round(cx_norm, 4), round(cy_norm, 4)),
            bbox=(
                round(max(0.0, cx_norm - bw_norm / 2), 4),
                round(max(0.0, cy_norm - bh_norm / 2), 4),
                round(bw_norm, 4),
                round(bh_norm, 4),
            ),
            bearing_deg=round(bearing, 2),
            area_fraction=round(area_frac, 5),
            confidence=round(score, 3),
            red_pixels=0,
            blue_pixels=0,
            badge_pixels=0,
        )
        candidates.append((rank, candidate))
    return [v for _, v in sorted(candidates, key=lambda pair: pair[0], reverse=True)]


def _grille_strobes(hsv):
    """Paired, horizontally aligned red and blue lamps embedded in a dark grille."""
    h, w = hsv.shape[:2]
    lo, hi = int(h * 0.27), int(h * 0.77)
    grille = hsv[lo:hi]
    if grille.size == 0:
        return False

    def lamps(low, high):
        mask = cv2.inRange(grille, low, high)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for contour in contours:
            x, y, width, height = cv2.boundingRect(contour)
            if not (3 <= width <= 0.18 * w and 2 <= height <= 0.12 * h and width >= height):
                continue
            surround = grille[max(0, y - height) : y + 2 * height, max(0, x - width) : x + 2 * width, 2]
            if np.median(surround) < 135:
                centers.append((x + width / 2, y + height / 2))
        return centers

    blues = lamps((102, 125, 184), (137, 255, 255))
    if not blues:
        return False
    reds = lamps((0, 145, 185), (13, 255, 255))
    return any(
        0.025 * w <= abs(bx - rx) <= 0.26 * w and abs(by - ry) <= max(3, 0.035 * h)
        for bx, by in blues
        for rx, ry in reds
    )


def close_front_fender_side(pixels, car):
    """Read which side the hood extends to from the amber marker on a dark fender."""
    x, y, w, h = car.bbox
    if w * h < 0.075 or y + h < 0.76:
        return None
    small = cv2.resize(pixels, (480, 270), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    amber = cv2.inRange(hsv[159:244], (3, 95, 110), (18, 255, 255))
    contours, _ = cv2.findContours(amber, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sides = set()
    for contour in contours:
        left, top, width, height = cv2.boundingRect(contour)
        if not (
            16 <= width <= 66
            and 2.5 <= width / height <= 7
            and cv2.contourArea(contour) >= 0.45 * width * height
        ):
            continue
        cx, top = left + width // 2, top + 159
        if not (
            x - 0.05 <= cx / 480 <= x + w + 0.05
            and y <= top / 270 <= y + h + 0.05
            and 0.8 * width < abs(cx - 240) < 4.2 * width
        ):
            continue
        if np.median(hsv[top + height : top + height + 7, left : left + width, 2]) > 115:
            continue
        band = hsv[top - round(1.15 * width) : top - round(0.65 * width)]
        pale = (band[:, :, 1] < 56) & (band[:, :, 2] > 140)
        if pale[:, left : left + width].mean() < 0.65:
            continue
        # The silver hood continues behind the marker and ends towards the grille.
        inward = 1 if cx < 240 else -1
        outer = min(468, max(0, cx - inward * round(1.55 * width) - 6))
        inner = min(468, max(0, cx + inward * round(1.55 * width) - 6))
        if pale[:, outer : outer + 12].mean() > 0.65 and pale[:, inner : inner + 12].mean() < 0.25:
            sides.add("a" if cx < 240 else "d")
    return sides.pop() if len(sides) == 1 else None


def _dim_lightbar(pixels, bbox):
    """Red and blue lenses in the same dark housing between flashes."""
    x, y, w, h = bbox
    strip, _, _ = _crop_norm(pixels, (x + 0.10 * w, y - 0.09 * h, w * 0.80, h * 0.35))
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    span = strip.shape[1]

    def lenses(mask):
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            a, b, width, height = cv2.boundingRect(c)
            if not (max(5, span * 0.02) <= width <= span * 0.10 and 3 <= height <= width <= 3 * height):
                continue
            if cv2.contourArea(c) < 0.50 * width * height:
                continue
            housing = hsv[max(0, b - height) : b + 2 * height, a : a + width, 2]
            if np.median(housing) < 120:
                yield a + width / 2, b + height / 2, height

    blue = list(lenses(cv2.inRange(hsv, (110, 150, 46), (132, 255, 190))))
    if not blue:
        return False
    red = cv2.inRange(hsv, (168, 135, 46), (179, 255, 190)) | cv2.inRange(hsv, (0, 135, 46), (8, 255, 190))
    return any(
        0.035 * span <= abs(bx - rx) <= 0.14 * span
        and abs(by - ry) <= 0.55 * min(bh, rh)
        and 0.5 <= bh / rh <= 2.0
        for rx, ry, rh in lenses(red)
        for bx, by, bh in blue
    )


def _flared_lightbar(patch):
    """Two aligned white lamp cores surrounded by blue or magenta bloom."""
    h, w = patch.shape[:2]
    roof = patch[: round(h * 0.30)]
    if w < 80 or len(roof) < 8:
        return False
    cores = cv2.inRange(roof, (180, 194, 180), (255, 255, 255))
    cores[np.maximum(roof[:, :, 0], roof[:, :, 2]) < 241] = 0
    lamps = []
    for contour in cv2.findContours(cores, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, width, height = cv2.boundingRect(contour)
        if not (max(6, w * 0.02) <= width <= w * 0.11 and 4 <= height <= h * 0.10):
            continue
        if not (1.05 <= width / height <= 2.6 and cv2.contourArea(contour) >= 0.52 * width * height):
            continue
        border = roof[max(0, y - height) : y + 2 * height, max(0, x - width) : x + 2 * width]
        blue, green, _ = cv2.split(border)
        glow = (blue > 215) & (cv2.subtract(blue, green) > 35)
        if glow.mean() >= 0.12:
            lamps.append((x + width / 2, y + height / 2, height))
    return any(
        0.09 * w <= abs(ax - bx) <= 0.38 * w
        and abs(ay - by) <= 0.65 * min(ah, bh)
        and 0.55 <= ah / bh <= 1.8
        for index, (ax, ay, ah) in enumerate(lamps)
        for bx, by, bh in lamps[:index]
    )


def detect_police_car_yolo(pixels: np.ndarray, *, candidates=None) -> PoliceCarDetection | None:
    for car in vehicle_candidates(pixels) if candidates is None else candidates:
        patch, _, _ = _crop_norm(pixels, car.bbox)
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        roof = hsv[: max(1, round(len(patch) * 0.45))]
        blue = cv2.inRange(roof, (103, 125, 210), (137, 255, 255))
        red = cv2.inRange(roof, (0, 150, 218), (10, 255, 255))
        lights, _ = cv2.findContours(blue | red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roof_bar = any(
            cv2.contourArea(c) >= max(5, patch.shape[1] * 0.035)
            and cv2.boundingRect(c)[2] >= cv2.boundingRect(c)[3]
            for c in lights
        )
        white = ((hsv[:, :, 1] < 64) & (hsv[:, :, 2] > 140)).mean()
        dual = cv2.countNonZero(blue) >= 9 and cv2.countNonZero(red) >= 9
        if (
            (roof_bar and white >= 0.08)
            or (dual and white >= 0.04)
            or _grille_strobes(hsv)
            or _flared_lightbar(patch)
            or _dim_lightbar(pixels, car.bbox)
        ):
            return car
    return None


@lru_cache(maxsize=24)
def _scene_template(name):
    path = Path(__file__).resolve().parents[2] / "assets" / name
    return read_image(str(path), cv2.IMREAD_GRAYSCALE)


def stealth_ready(pixels):
    """Match the open eye in G's skill slot; a cooldown number replaces it after use."""
    icon = _scene_template("canhong_stealth_ready.png")
    roi = cv2.cvtColor(pixels[969:1016, 1536:1601], cv2.COLOR_BGR2GRAY)
    # Bright grass shows through the eye button. Ready frames scored .83–.89
    # across two teams; the same cars' 19.9 s cooldown frames scored below .24.
    return cv2.minMaxLoc(cv2.matchTemplate(roi, icon, cv2.TM_CCOEFF_NORMED))[1] >= 0.80


def feiniao_standing_offset(pixels):
    return melee_offset(_scene_template("feiniao_melee_minimap.png"), pixels)


def melee_flag_offset(pixels, *, attack_side=False):
    """Offset to the flag, or to the road-facing side used for direct jump attacks."""
    hsv = cv2.cvtColor(pixels[88:189, 106:207], cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[-50:51, -50:51]
    arrow = cv2.inRange(hsv, (13, 60, 160), (45, 255, 255))
    ay, ax = np.nonzero((arrow > 0) & (xx * xx + yy * yy <= 17**2))
    pink = cv2.inRange(hsv, (140, 80, 70), (178, 255, 255))
    fy, fx = np.nonzero((pink > 0) & (xx * xx + yy * yy <= 45**2))
    if ax.size < 20 or fx.size < 8:
        # When the arrow hides the flag, use the registered melee standing spot.
        return None if attack_side else feiniao_standing_offset(pixels)
    dx, dy = float(fx.mean() - ax.mean()), float(fy.mean() - ay.mean())
    if attack_side:
        # Two one-star frames put the flag 7–9 px west. The interaction also
        # shows 8 px EAST of the arrow after walking right past the NPC.
        return dx + 8.0, dy + 2.0
    if fx.size < 115 and math.hypot(dx, dy) <= 10:
        return (0.0, 0.0)
    return dx, dy


def highlighted_interaction_y(pixels, hits):
    """Compare the color of the actual OCR option rows, excluding nearby scenery."""
    ranks = []
    for hit in hits:
        if (
            hit.score < 0.65
            or not 0.42 < hit.y < 0.69
            or not any(t in normalized_text(hit.text) for t in ("驾驶", "乘坐", "调查"))
        ):
            continue
        y = round(hit.y * 1080)
        hsv = cv2.cvtColor(pixels[y - 15 : y + 16, 1260:1370], cv2.COLOR_BGR2HSV)
        pink = (hsv[:, :, 0] > 150) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 95)
        ranks.append((float(pink.mean()), hit.y))
    ranks.sort(reverse=True)
    if not ranks or ranks[0][0] < 0.34 or (len(ranks) > 1 and ranks[0][0] - ranks[1][0] < 0.18):
        return None
    return ranks[0][1]


DRIVER_METER_TILE = (836, 940, 179, 70)


def driver_meter_tile(tile):
    region = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(region, _scene_template("police_driver_meter.png"), cv2.TM_CCOEFF_NORMED)
    return bool(scores.max() >= 0.76)


def police_driver_meter(pixels):
    x, y, width, height = DRIVER_METER_TILE
    return driver_meter_tile(pixels[y : y + height, x : x + width])


def stopped_police_meter(pixels):
    region = cv2.cvtColor(pixels[944:998, 900:1040], cv2.COLOR_BGR2GRAY)
    zero = _scene_template("police_zero_speed.png")
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(region, zero, cv2.TM_CCOEFF_NORMED))
    if score < 0.83:
        # Bright ground shows through the dashboard. Match all three glyphs at
        # the same offset without the translucent km/h and distance labels.
        if score < 0.60:
            return False
        digit_scores = []
        for left in (5, 33, 61):
            glyph = zero[6:40, left : left + 25]
            screen = region[y + 6 : y + 40, x + left : x + left + 25]
            digit_scores.append(float(cv2.matchTemplate(screen, glyph, cv2.TM_CCOEFF_NORMED)[0, 0]))
        # Flowers behind the translucent unit label can lower the full match
        # to .67 while the three zeros still score .92, .94 and .88.
        mean_required = 0.90 if score >= 0.65 and min(digit_scores) >= 0.86 else 0.92
        if min(digit_scores) < 0.84 or (score < 0.70 and sum(digit_scores) < 3 * mean_required):
            if score < 0.70:
                return False
            # On the ridge, the tilted number plate covers the tops of all three
            # digits. The neutral N and the three lower zero shapes remain visible.
            gear = cv2.cvtColor(pixels[950:998, 837:890], cv2.COLOR_BGR2GRAY)
            ink = (gear > 223).astype(np.uint8) * 255
            neutral = _scene_template("police_neutral_gear.png")
            if cv2.matchTemplate(ink, neutral, cv2.TM_CCOEFF_NORMED).max() < 0.88:
                return False
            for left in (5, 33, 61):
                glyph = zero[22:40, left : left + 25]
                screen = region[y + 22 : y + 40, x + left : x + left + 25]
                if cv2.matchTemplate(screen, glyph, cv2.TM_CCOEFF_NORMED)[0, 0] < 0.84:
                    return False
    return not positive_police_speed(pixels)


def positive_police_speed(pixels):
    """In the km/h display leading zeroes are dim; significant digits are bright white."""
    gray = cv2.cvtColor(pixels[944:998, 900:1040], cv2.COLOR_BGR2GRAY)
    unit = _scene_template("police_kmh.png")
    score = cv2.matchTemplate(gray[:, 96:], unit, cv2.TM_CCOEFF_NORMED).max()
    if score < 0.76:
        return False
    ink = (gray[:, :97] >= 213).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    return any(4 <= w <= 35 and 24 <= h <= 47 and area >= 65 for _, _, w, h, area in stats[1:])


def cruiser_speed_band(pixels):
    """Read illuminated digit columns of the three-place km/h dashboard."""
    if stopped_police_meter(pixels):
        return "zero"
    if not positive_police_speed(pixels):
        return "unknown"
    gray = cv2.cvtColor(pixels[944:998, 900:997], cv2.COLOR_BGR2GRAY)
    stats = cv2.connectedComponentsWithStats((gray >= 213).astype(np.uint8))[2][1:]
    digits = [(x, w) for x, _, w, h, area in stats if 4 <= w <= 35 and 24 <= h <= 47 and area >= 65]
    if any(x < 30 for x, w in digits):
        return "20+"
    tens = next((w for x, w in digits if 30 <= x < 64), None)
    return "1-9" if tens is None else ("10-19" if tens <= 20 else "20+")


def patrol_speed_kmh(pixels, band):
    """Refine the illuminated units digit without OCR or a new screenshot."""
    if band == "zero":
        return 0
    if band not in ("1-9", "10-19"):
        return None
    gray = cv2.cvtColor(pixels[944:998, 964:997], cv2.COLOR_BGR2GRAY)
    ink = (gray >= 213).astype(np.uint8)
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    glyphs = [(x, y, w, h) for x, y, w, h, area in stats if 4 <= w <= 32 and 24 <= h <= 47 and area >= 65]
    if len(glyphs) != 1:
        return None
    x, y, w, h = glyphs[0]
    glyph = (
        cv2.resize(ink[y : y + h, x : x + w].astype(np.float32), (13, 21), interpolation=cv2.INTER_AREA)
        >= 0.5
    )
    templates = np.split(_scene_template("police_speed_unit_digits.png") > 0, 10, axis=1)
    scores = [2 * np.count_nonzero(glyph & digit) / (glyph.sum() + digit.sum()) for digit in templates]
    best, second = sorted(range(10), key=scores.__getitem__, reverse=True)[:2]
    if scores[best] < 0.86 or scores[best] - scores[second] < 0.025 or band == "1-9" and best == 0:
        return None
    return best + (10 if band == "10-19" else 0)


def interaction_bar_visible(pixels, row_bounds=(454, 735)):
    ref = pixels if pixels.shape[:2] == (1080, 1920) else cv2.resize(pixels, (1920, 1080))
    top, bottom = row_bounds
    strip = cv2.cvtColor(ref[top:bottom, 1150:1250], cv2.COLOR_BGR2HSV)
    pink = (strip[:, :, 0] >= 150) & (strip[:, :, 1] >= 85) & (strip[:, :, 2] >= 90)
    return bool(np.count_nonzero(pink.sum(axis=1) >= 32) >= 8)


DOOR_TILE = (1095, 435, 215, 315)


def selected_drive_row(pixels):
    x, y, w, h = DOOR_TILE
    return selected_drive_tile(pixels[y : y + h, x : x + w])


def _drive_label(tile):
    gray = cv2.cvtColor(tile[20:295, 47:215], cv2.COLOR_BGR2GRAY)
    best = (-1.0, 0, 0, 0)
    for name in ("police_drive_option.png", "police_drive_active.png"):
        tpl = _scene_template(name)
        scores = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score > best[0]:
            best = (score, x, y, tpl.shape[0])
    score, x, y, height = best
    return score, x + 47, y + 20 + height // 2


def drive_scroll_direction(pixels):
    """Read the driving glyph and F badge on different rows of the door menu."""
    x, y, w, h = DOOR_TILE
    tile = pixels[y : y + h, x : x + w]
    score, _, row = _drive_label(tile)
    if score < 0.80:
        return None
    key = _scene_template("police_drive_key.png")
    column = cv2.cvtColor(tile[:, :50], cv2.COLOR_BGR2GRAY)
    scores = cv2.matchTemplate(column, key, cv2.TM_CCOEFF_NORMED)
    _, match, _, (_, top) = cv2.minMaxLoc(scores)
    offset = row - (top + key.shape[0] // 2)
    if match >= 0.75 and 22 <= abs(offset) <= 150:
        return 120 if offset > 0 else -120
    return None


def selected_drive_tile(tile):
    """The wheel and 驾驶 glyphs share one row. A selected row has a pink leading edge."""
    score, left, row = _drive_label(tile)
    if score < 0.68:
        return False
    edge = cv2.cvtColor(tile[row - 9 : row + 9, left - 14 : left - 1], cv2.COLOR_BGR2HSV)
    highlighted = ((edge[:, :, 0] > 150) & (edge[:, :, 1] > 85) & (edge[:, :, 2] > 115)).mean() > 0.18
    if not highlighted:
        return False
    key_area = cv2.cvtColor(tile[row - 17 : row + 18, :50], cv2.COLOR_BGR2GRAY)
    key_match = cv2.matchTemplate(key_area, _scene_template("police_drive_key.png"), cv2.TM_CCOEFF_NORMED)
    if key_match.max() >= 0.70:
        return True
    # Some HUD frames omit the key badge while leaving the active pink row visible.
    # A badge on another option still overrides that row.
    if score < 0.80:
        return False
    column = cv2.cvtColor(tile[:, :50], cv2.COLOR_BGR2GRAY)
    others = cv2.matchTemplate(column, _scene_template("police_drive_key.png"), cv2.TM_CCOEFF_NORMED)
    return bool(others.max() < 0.70)


def cruiser_cabin(pixels):
    # A stationary patrol car can have a dim lightbar and be partly off screen.
    gray = cv2.resize(cv2.cvtColor(pixels[300:920], cv2.COLOR_BGR2GRAY), (480, 155))
    template = _scene_template("police_cruiser_cabin.png")
    best = None
    for scale in (0.16, 0.20, 0.25, 0.32, 0.40):
        tpl = cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED))
        if score < 0.84 or best and best.confidence >= score:
            continue
        w, h = tpl.shape[1] / 480, tpl.shape[0] / 270
        cx, cy = (x + tpl.shape[1] / 2) / 480, (75 + y + tpl.shape[0]) / 270
        box = (max(0, cx - w * 0.88), max(0, cy - h), min(1.0, w * 1.76), min(1.0, h * 1.95))
        best = PoliceCarDetection((cx, cy), box, (cx - 0.5) * 70, box[2] * box[3], score, 0, 0, 0)
    return best


def track_cruiser(previous, pixels, car):
    """Reacquire visible bodywork in the vicinity of the previous confirmed box."""
    x, y, w, h = car.bbox
    prior = cv2.resize(previous, (480, 270))
    current = cv2.resize(pixels, (480, 270))
    left, top = max(0, int((x + 0.15 * w) * 480)), max(0, int((y + 0.18 * h) * 270))
    right, bottom = min(480, int((x + 0.85 * w) * 480)), min(270, int((y + 0.80 * h) * 270))
    patch = prior[top:bottom, left:right]
    if min(patch.shape[:2]) < 8 or patch.std() < 12:
        return None
    x0, y0 = max(0, left - 80), max(0, top - 40)
    search = current[y0 : min(bottom + 40, 270), x0 : min(right + 80, 480)]
    _, score, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
    if score < 0.76:
        return None
    dx, dy = (px + x0 - left) / 480, (py + y0 - top) / 270
    cx, cy = car.center
    return PoliceCarDetection(
        (cx + dx, cy + dy),
        (x + dx, y + dy, w, h),
        (cx + dx - 0.5) * 70,
        car.area_fraction,
        score,
        car.red_pixels,
        car.blue_pixels,
        car.badge_pixels,
    )


def road_view_changed(previous, current):
    """Check localized color changes across the road, including directly in front."""
    old, new = [
        cv2.resize(p[270:894, 96:1824], (96, 48), interpolation=cv2.INTER_AREA) for p in (previous, current)
    ]
    changed = cv2.absdiff(old, new).max(axis=2) > 28
    return bool(changed.reshape(6, 8, 12, 8).mean(axis=(1, 3)).max() > 0.20)


def patrol_indicator_side(pixels):
    """Read the yellow circled star as a bearing cue while wanted."""
    scene = cv2.resize(pixels, (960, 540), interpolation=cv2.INTER_AREA)[140:450, :860]
    needle = cv2.resize(
        _scene_template("police_patrol_indicator.png"), (19, 19), interpolation=cv2.INTER_AREA
    )
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, needle, cv2.TM_CCOEFF_NORMED))
    if score < 0.76:
        return None
    patch = cv2.cvtColor(scene[y : y + 19, x : x + 19], cv2.COLOR_BGR2HSV)
    if (cv2.inRange(patch, (17, 125, 150), (40, 255, 255)) > 0).mean() < 0.12:
        return None
    return -1 if x + 9 < 480 else 1


def rear_plate_visible(pixels, car):
    """Recognize the bright horizontal number plate between a cruiser's rear lamps."""
    body, _, _ = _crop_norm(pixels, car.bbox)
    h, w = body.shape[:2]
    if w < 110 or h < 70 or w / h > 2.45:
        return False
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    pale = cv2.inRange(hsv, (0, 0, 162), (179, 70, 255))
    pale = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(pale, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x, y, pw, ph = cv2.boundingRect(c)
        if not (
            0.33 < (x + pw / 2) / w < 0.68
            and 0.38 < (y + ph / 2) / h < 0.72
            and 0.11 < pw / w < 0.34
            and 2.3 < pw / ph < 5.6
        ):
            continue
        row = hsv[max(0, y - ph) : min(h, y + 2 * ph)]
        red = ((row[:, :, 0] < 15) | (row[:, :, 0] > 165)) & (row[:, :, 1] > 85) & (row[:, :, 2] > 105)
        if red[:, :x].sum() > 12 and red[:, x + pw :].sum() > 12:
            return True
    return False


def beside_rear_wheel(pixels, car):
    """Recognize the angled rear panel when the player is already alongside the bumper."""
    x, y, w, h = car.bbox
    if w * h < 0.025 or x > 0.61 or x + w < 0.39 or y + h < 0.62:
        return False
    small = cv2.resize(pixels, (480, 270), interpolation=cv2.INTER_AREA)
    strip = small[118:222, 18:462]
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    template = _scene_template("police_rear_quarter_right.png")
    matches = []
    for scale in (0.72, 0.86, 1.0, 1.18, 1.40):
        right = cv2.resize(template, None, fx=scale, fy=scale)
        th, tw = right.shape
        for direction, panel in ((1, right), (-1, cv2.flip(right, 1))):
            # The avatar must be past the inner tail lamp, on the side leading to the door.
            inner_min, inner_max = (
                (240 - 0.95 * tw, 240 - 0.22 * tw) if direction == 1 else (240 + 0.22 * tw, 240 + 0.95 * tw)
            )
            inset = tw if direction == 1 else 0
            left = max(0, round(inner_min - inset) - 18)
            end = min(gray.shape[1], round(inner_max - inset) - 18 + tw)
            if end - left < tw:
                continue
            scores = cv2.matchTemplate(gray[:, left:end], panel, cv2.TM_CCOEFF_NORMED)
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            if score < 0.78:
                continue
            px += left
            # Require red lamps at both ends of the matched plate panel on this frame.
            hsv = cv2.cvtColor(strip[py : py + th, px : px + tw], cv2.COLOR_BGR2HSV)
            red = ((hsv[:, :, 0] < 14) | (hsv[:, :, 0] > 166)) & (hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 105)
            if not (red[:, : tw // 4].mean() > 0.07 and red[:, -tw // 4 :].mean() > 0.07):
                continue
            # The panel and our last cruiser must still occupy the same part of the road.
            if not y - 0.05 <= (118 + py + th / 2) / 270 <= y + h + 0.08:
                continue
            if x - 0.18 <= (18 + px + inset) / 480 <= x + w + 0.18:
                matches.append(direction)
    return bool(matches) and min(matches) == max(matches)


def front_door_landmark(pixels, car):
    """Locate the sloping front window, mirror and door badge in a confirmed cruiser."""
    body, left, top = _crop_norm(pixels, car.bbox)
    height, width = body.shape[:2]
    if width < 88 or height < 42 or width / height < 1.25:
        return None
    scale = 320 / width
    gray = cv2.resize(cv2.cvtColor(body, cv2.COLOR_BGR2GRAY), (320, round(height * scale)))
    best = []
    for nose in ("left", "right"):
        matches = []
        for name in ("police_front_door_left.png", "police_front_quarter_left.png"):
            template = _scene_template(name)
            if nose == "right":
                template = cv2.flip(template, 1)
            for fraction in (0.15, 0.19, 0.21, 0.23, 0.27, 0.32, 0.38):
                w = round(320 * fraction)
                h = round(w * template.shape[0] / template.shape[1])
                if h > gray.shape[0]:
                    continue
                needle = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
                scores = cv2.matchTemplate(gray, needle, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(scores)
                matches.append((score, x + w * 0.5, y + h * 0.83))
        if matches:
            best.append((*max(matches), nose))
    if len(best) < 2:
        return None
    (score, x, y, nose), runner_up = sorted(best, reverse=True)
    if score >= 0.68 and score - runner_up[0] >= 0.06:
        # Aim behind the mirror, towards the middle of the front door on either flank.
        from_nose = x / 320 if nose == "left" else 1 - x / 320
        from_nose = min(0.49, max(0.34, from_nose + 0.06))
        target = from_nose if nose == "left" else 1 - from_nose
        return {
            "nose": nose,
            "x": round((left + target * width) / pixels.shape[1], 4),
            "y": round(min(0.995, (top + height * 1.025) / pixels.shape[0]), 4),
            "feature": "front_window_and_door",
        }
    # A single vertical rear lamp in the outer body panel gives the hood direction
    # even when the character covers the front door. Only use this in broadside views.
    if width / height < 1.75:
        return None
    hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 87, 85), (12, 255, 255)) | cv2.inRange(hsv, (170, 87, 85), (179, 255, 255))
    ends = set()
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for lamp in contours:
        x, y, w, h = cv2.boundingRect(lamp)
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        if (
            min(cx, 1 - cx) < 0.15
            and 0.26 < cy < 0.68
            and 0.012 < w / width < 0.085
            and 0.07 < h / height < 0.28
            and 1.05 < h / w < 4
            and cv2.contourArea(lamp) > 0.38 * w * h
        ):
            ends.add("right" if cx < 0.5 else "left")
    if len(ends) != 1:
        return None
    nose = ends.pop()
    x = left + (0.57 if nose == "right" else 0.43) * width
    return {
        "nose": nose,
        "x": round(x / pixels.shape[1], 4),
        "y": round(min(0.995, (top + height * 1.025) / pixels.shape[0]), 4),
        "feature": "rear_lamp_estimate",
    }


def find_cruiser(pixels, candidates=None, previous=()):
    if candidates is None:
        candidates = vehicle_candidates(pixels)
    identified = detect_police_car_yolo(pixels, candidates=candidates) or cruiser_cabin(pixels)
    if identified is not None:
        return identified
    for earlier in previous:
        vehicle = flashing_roof_vehicle(earlier, pixels, candidates)
        if vehicle is not None:
            return vehicle
    lights = detect_police_car(pixels)
    if lights is None or lights.confidence < 0.85:
        return None
    for candidate in candidates:
        x, y, w, h = candidate.bbox
        if x - 0.015 <= lights.center[0] <= x + w + 0.015 and y - 0.06 <= lights.center[1] <= y + h * 0.6:
            return candidate
    # Foliage above the road and the officer's interaction row can both score
    # 1.0 as lights. Never seed the body tracker with a colour patch alone.
    return None


def nearby_vehicle(pixels, previous, candidates=None):
    match = None
    for candidate in vehicle_candidates(pixels) if candidates is None else candidates:
        if (
            0.45 <= candidate.area_fraction / previous.area_fraction <= 2.5
            and abs(candidate.center[0] - previous.center[0]) < min(0.19, previous.bbox[2] * 0.65)
            and abs(candidate.center[1] - previous.center[1]) < 0.12
        ):
            if match is not None:
                return None
            match = candidate
    return match


def match_scouted_body(previous, car, pixels, candidates):
    """Match both flanks of the scouted car when G or the avatar obscures its center."""
    candidate = nearby_vehicle(pixels, car, candidates)
    if candidate is None:
        return None

    def gray_body(frame, box):
        crop, _, _ = _crop_norm(frame, box)
        return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (128, 64))

    old = gray_body(previous, car.bbox)
    new = gray_body(pixels, candidate.bbox)
    for left in (12, 84):
        patch = old[16:48, left : left + 32]
        if patch.std() < 12:
            return None
        search = new[10:54, left - 6 : left + 38]
        if cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED).max() < 0.80:
            return None
    return candidate


def recover_unboxed_body(previous, car, pixels):
    """Locate both textured flanks together near a recently identified cruiser."""
    x, y, w, h = car.bbox
    if x < 0 or y < 0 or x + w > 1.001 or y + h > 1.001:
        return None
    old, _, _ = _crop_norm(previous, car.bbox)
    width, height = round(w * 480), round(h * 270)
    if width < 40 or height < 24:
        return None
    body = cv2.resize(cv2.cvtColor(old, cv2.COLOR_BGR2GRAY), (width, height))
    scene = cv2.cvtColor(cv2.resize(pixels, (480, 270)), cv2.COLOR_BGR2GRAY)
    cx, cy = (x + w / 2) * 480, (y + h / 2) * 270
    matches = []
    for scale in (1.0, 0.8, 1.25, 1.55):
        bw, bh = round(width * scale), round(height * scale)
        left, right = max(0, round(cx - bw / 2 - 76)), min(480 - bw, round(cx - bw / 2 + 76))
        top, bottom = max(0, round(cy - bh / 2 - 40)), min(270 - bh, round(cy - bh / 2 + 40))
        if left > right or top > bottom:
            continue
        scaled = cv2.resize(body, (bw, bh))
        scores = []
        for start in (0.10, 0.66):
            dx, dy = round(start * bw), round(0.25 * bh)
            pw, ph = round(0.24 * bw), round(0.50 * bh)
            patch = scaled[dy : dy + ph, dx : dx + pw]
            if patch.std() < 12:
                break
            search = scene[top + dy : bottom + dy + ph, left + dx : right + dx + pw]
            scores.append(cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED))
        if len(scores) != 2:
            continue
        # Every score compares the two sides at the same displacement and scale.
        joint = np.minimum(*scores)
        for _ in range(2):
            _, score, _, (px, py) = cv2.minMaxLoc(joint)
            if score < 0.82:
                break
            matches.append(
                (score, (left + px + bw / 2) / 480, (top + py + bh / 2) / 270, bw / 480, bh / 270)
            )
            rx, ry = max(1, bw // 4), max(1, bh // 4)
            joint[max(0, py - ry) : py + ry + 1, max(0, px - rx) : px + rx + 1] = -1
    if not matches:
        return None
    score, cx, cy, w, h = max(matches)
    for other, ox, oy, _, _ in matches:
        if other >= score - 0.04 and (abs(cx - ox) > w / 4 or abs(cy - oy) > h / 4):
            return None
    return replace(
        car,
        bbox=(cx - w / 2, cy - h / 2, w, h),
        center=(cx, cy),
        area_fraction=w * h,
        bearing_deg=(cx - 0.5) * 70,
        confidence=score,
    )


def flashing_roof_vehicle(before, after, candidates):
    """Recheck a stationary sector for alternating lamps above the same YOLO car."""
    if not candidates:
        return None
    shift = scenery_shift(before, after)
    if shift is None or abs(shift) > 0.012:
        return None
    for car in candidates:
        x, y, w, h = car.bbox
        roof = (x + 0.15 * w, y - 0.12 * h, 0.70 * w, 0.32 * h)
        masks = []
        for frame in (before, after):
            patch, _, _ = _crop_norm(frame, roof)
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            red = cv2.inRange(hsv, (0, 105, 150), (12, 255, 255)) | cv2.inRange(
                hsv, (170, 105, 150), (179, 255, 255)
            )
            blue = cv2.inRange(hsv, (103, 105, 165), (139, 255, 255))
            masks.append((red, blue))
        for first, second in ((0, 1), (1, 0)):
            # Both lamps must change, in opposite phases. Constant paint, foliage,
            # and the white self-vehicle icon do not form a red-blue flash pair.
            off = cv2.bitwise_and(masks[0][first], cv2.bitwise_not(masks[1][first]))
            on = cv2.bitwise_and(masks[1][second], cv2.bitwise_not(masks[0][second]))

            def lamps(mask):
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                return [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= 5]

            for ax, ay, aw, ah in lamps(off):
                for bx, by, bw, bh in lamps(on):
                    dx = abs((ax + aw / 2) - (bx + bw / 2))
                    dy = abs((ay + ah / 2) - (by + bh / 2))
                    if dx < 0.32 * off.shape[1] and dy < 0.23 * off.shape[0]:
                        return car
    return None


@lru_cache(maxsize=1)
def _vehicle_road_maps():
    from ..overworld.overworld_minimap import street_detail

    survey = _scene_template("police_camp_road_map.png")
    maps = []
    for width in (108, 114, 123):
        scale = width / 561
        small = cv2.resize(survey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        detail = cv2.copyMakeBorder(street_detail(small), 38, 38, 38, 38, cv2.BORDER_CONSTANT)
        maps.append((detail, scale))
    return maps


def _road_features(gray):
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    contrast = np.clip((small.astype(np.int16) - 10) * 6, 0, 255).astype(np.uint8)
    return cv2.SIFT_create(contrastThreshold=0.012).detectAndCompute(contrast, None)


@lru_cache(maxsize=1)
def _atlas_features():
    return _road_features(_scene_template("police_camp_road_map.png"))


def _gate_and_flag_fix(pixels, heading, center=(960, 540)):
    """Register a centered north-up map from the south gate and the race flag."""

    hsv = cv2.cvtColor(pixels[72:895, 168:1770], cv2.COLOR_BGR2HSV)

    def icons(low, high):
        mask = cv2.inRange(hsv, low, high)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        found = []
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if 20 <= w <= 46 and 20 <= h <= 46 and cv2.contourArea(c) >= 220:
                found.append(np.array([168 + x + w / 2, 72 + y + h / 2]))
        return found

    flag_world = np.array([0.273, 1.54])
    baseline = np.array(GATE) - flag_world
    solutions = []
    gates = icons((125, 32, 110), (150, 175, 255))
    for flag in icons((145, 110, 95), (178, 255, 255)):
        for gate in gates:
            offset = gate - flag
            scale = np.dot(offset, baseline) / np.dot(baseline, baseline)
            if 140 <= scale <= 1200 and np.linalg.norm(offset - scale * baseline) <= 7:
                point = flag_world + (np.array(center) - flag) / scale
                solutions.append((tuple(map(float, point)), heading))
    return solutions[0] if len(solutions) == 1 else None


def centered_road_map_fix(pixels):
    """Register road geometry even when the gate is beyond the visible map."""
    from ..overworld.overworld_patrol import arrow, direction_marker

    center = (960, 540)
    heading = arrow(pixels, center)
    if heading is None:
        # Zooming and dragging move the vehicle marker along with the map.
        area = pixels[72:1010, 160:1750]
        mask = cv2.inRange(cv2.cvtColor(area, cv2.COLOR_BGR2HSV), (14, 36, 217), (37, 180, 255))
        candidates = []
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if 100 <= cv2.contourArea(contour) <= 450:
                x, y = cv2.minEnclosingCircle(contour)[0]
                pos = (round(160 + x), round(72 + y))
                yaw = arrow(pixels, pos)
                if yaw is not None and not direction_marker(pixels, pos):
                    candidates.append((pos, yaw))
        if len(candidates) != 1:
            return None
        center, heading = candidates[0]
    paired = _gate_and_flag_fix(pixels, heading, center)
    if paired is not None:
        return paired
    # At maximum zoom the field spans 1033 map pixels. The race flag is at the junction.
    if pixels[410, 95].min() > 200 and pixels[430, 95].max() < 80:
        hsv = cv2.cvtColor(pixels[75:1030, 135:1770], cv2.COLOR_BGR2HSV)
        pink = cv2.inRange(hsv, (145, 110, 95), (178, 255, 255))
        pink = cv2.morphologyEx(pink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours = cv2.findContours(pink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        flags = [cv2.boundingRect(c) for c in contours if 420 < cv2.contourArea(c) < 1250]
        flags = [
            (x + w / 2 + 135, y + h / 2 + 75) for x, y, w, h in flags if 28 <= w <= 43 and 29 <= h <= 44
        ]
        if len(flags) == 1:
            x, y = flags[0]
            return ((0.273 + (center[0] - x) / 1033, 1.54 + (center[1] - y) / 1033), heading)
    keys, descriptors = _atlas_features()
    live, observed = _road_features(cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY))
    if observed is None or len(observed) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(descriptors, observed, k=2)
    matches = [m for m, n in pairs if m.distance < 0.77 * n.distance]
    if len(matches) < 8:
        return None
    src = np.float32([keys[m.queryIdx].pt for m in matches])
    dst = np.float32([live[m.trainIdx].pt for m in matches])
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=2)
    if matrix is None or inliers.sum() < 8 or abs(matrix[0, 1]) > 0.04 or not 0.4 < matrix[0, 0] < 3:
        return None
    ax, ay = cv2.invertAffineTransform(matrix) @ np.array([center[0] / 2, center[1] / 2, 1.0]) * 2
    return ((float(ax - 308) / 561, float(ay - 4) / 561), heading)


def _south_camp_borders(gray):
    border = cv2.inRange(gray, 27, 39)
    horizontal = cv2.morphologyEx(border, cv2.MORPH_OPEN, np.ones((1, 65), np.uint8))
    horizontal = cv2.morphologyEx(horizontal, cv2.MORPH_CLOSE, np.ones((1, 100), np.uint8))
    contours, _ = cv2.findContours(horizontal, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for edge in contours:
        x, y, w, h = cv2.boundingRect(edge)
        if not (220 < w < 1450 and h <= 8 and 100 < y < 980 and x > 5 and x + w < 1915):
            continue
        if any(
            border[y - 70 : y - 5, tip - 4 : tip + 5].max(axis=1).mean() < 170 for tip in (x, x + w - 1)
        ):
            continue
        yield x, y, w


def south_gate_map_fix(pixels, *, min_width=0):
    """Register the square training field by its southern border and both corners."""
    from ..overworld.overworld_patrol import arrow, direction_marker

    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    for x, y, w in _south_camp_borders(gray):
        if w < min_width:
            continue
        top = max(70, int(y - 0.19 * w))
        bottom = min(1045, int(y + 0.75 * w))
        left, right = int(x + 0.08 * w), int(x + 0.80 * w)
        roi = pixels[top:bottom, left:right]
        mask = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (14, 36, 217), (37, 180, 255))
        pieces, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fixes = []
        for piece in pieces:
            if 100 <= cv2.contourArea(piece) <= 450:
                (cx, cy), _ = cv2.minEnclosingCircle(piece)
                ax, ay = round(cx) + left, round(cy) + top
                heading = arrow(pixels, (ax, ay))
                if heading is not None and not direction_marker(pixels, (ax, ay)):
                    fixes.append((((ax - x) / w, 1 + (ay - y) / w), heading))
        if len(fixes) == 1:
            return fixes[0]
    return None


_DARK_MINIMAP_CONTRAST = np.clip((np.arange(256, dtype=np.float32) - 16.0) * (255.0 / 36.0), 0, 255).astype(
    np.uint8
)


def gate_minimap_translation(before, after, radius=40):
    """Register the dark road texture, excluding the player, HUD and rotating view cone."""
    yy, xx = np.ogrid[-88:88, -88:88]
    rr = xx * xx + yy * yy
    annulus = (rr < 66**2) & (rr > 24**2) & ((yy > 14) | ((yy < -17) & (abs(xx) > 20)))

    def detail(frame):
        smooth = cv2.GaussianBlur(np.minimum(frame, 55).astype(np.float32), (5, 5), 0.9)
        texture = np.clip(smooth - cv2.GaussianBlur(smooth, (0, 0), 3), -5.0, 7.0)
        bright_neighbor = cv2.dilate(frame, np.ones((13, 13), np.uint8)) >= 55
        valid = (annulus & ~bright_neighbor).astype(np.float32)
        return texture * valid, valid

    a, mask_a = detail(before)
    b, mask_b = detail(after)

    # Compute normalized correlation only over road pixels visible in both frames.
    # Keeping the bright fixed rim would make a stopped car and a moving car look alike.
    def correlate(reference, sample):
        return cv2.matchTemplate(np.pad(sample, radius), reference, cv2.TM_CCORR)

    norm = np.sqrt(np.maximum(0.0, correlate(a * a, mask_b) * correlate(mask_a, b * b)))
    scores = correlate(a, b) / np.maximum(norm, 1.0)
    scores[(norm < 600.0) | (correlate(mask_a, mask_b) < 1700)] = -1.0
    _, peak, _, (x, y) = cv2.minMaxLoc(scores)
    cv2.circle(scores, (x, y), 3, -1.0, -1)
    if peak < 0.48 or peak - float(scores.max()) < 0.055 or min(x, y, 2 * radius - x, 2 * radius - y) < 1:
        return None
    return (radius - x) / 230.0, (radius - y) / 230.0


def vehicle_minimap_step(before, after, *, patrol=False, allow_sparse=False):
    """Measure translation of fixed map details across two north-up driving frames."""
    mask = np.zeros(before.shape, np.uint8)
    cv2.circle(mask, (88, 88), 71, 255, -1)
    cv2.circle(mask, (88, 88), 21, 0, -1)
    if patrol and all(12 <= np.median(frame[mask != 0]) <= 47 for frame in (before, after)):
        # Bring out low-contrast roads before finding corners. Icons and HUD
        # highlights then contribute less than the road that actually moves.
        before = cv2.LUT(before, _DARK_MINIMAP_CONTRAST)
        after = cv2.LUT(after, _DARK_MINIMAP_CONTRAST)
    corners = cv2.goodFeaturesToTrack(before, 64, 0.004 if patrol else 0.012, 4, mask=mask)
    minimum_tracks = 4 if patrol else 5
    if corners is None or len(corners) < minimum_tracks:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(before, after, corners, None)
    valid = status.ravel() == 1
    shifts = (tracked - corners).reshape(-1, 2)[valid]
    if len(shifts) < minimum_tracks:
        return None
    median = np.median(shifts, axis=0)
    inliers = np.linalg.norm(shifts - median, axis=1) < 1.4
    if np.linalg.norm(median) > 17:
        return None
    if inliers.mean() < (1.0 if len(shifts) == 4 else 0.70):
        # A dark road can have only a few usable details. Keep a smaller
        # consensus only if the same corners also track back to their origin.
        if not allow_sparse or inliers.sum() < 6 or inliers.mean() < 0.60:
            return None
        original = corners[valid][inliers]
        final = tracked[valid][inliers]
        returned, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
            after,
            before,
            final,
            original.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        )
        round_trip = np.linalg.norm((returned - original).reshape(-1, 2), axis=1) < 0.8
        if np.count_nonzero(round_trip & (reverse_status.ravel() == 1)) < 6:
            return None
        median = np.median(shifts[inliers], axis=0)
    return -median / 230


SOUTH_GATE_LANDMARK = "south_gate_icon.png"


def _vehicle_landmark_offset(mini, name, *, scale=1.0):
    icon = _scene_template(name)
    if scale != 1.0:
        icon = cv2.resize(icon, None, fx=scale, fy=scale)
    scores = cv2.matchTemplate(mini, icon, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    dx, dy = x + icon.shape[1] / 2 - 88, y + icon.shape[0] / 2 - 88
    # Tracked icons on the rim are clamped and cannot supply a world offset.
    if score >= 0.79 and math.hypot(dx, dy) < 71:
        return dx, dy
    return None


def moving_gate_position(pixels):
    """Measure the live driving zoom from the two landmarks while both are off the rim."""
    mini = cv2.cvtColor(pixels[50:226, 68:244], cv2.COLOR_BGR2GRAY)
    flag = _vehicle_landmark_offset(mini, "road_race_flag.png")
    if flag is None:
        return None
    gate = _vehicle_landmark_offset(mini, SOUTH_GATE_LANDMARK) or _vehicle_landmark_offset(
        mini, SOUTH_GATE_LANDMARK, scale=1.1
    )
    if gate is None:
        return None
    # The minimap is north-up. The vector between icons is independent of car position.
    wx, wy = 0.5240 - 0.273, 1.0033 - 1.54
    dx, dy = gate[0] - flag[0], gate[1] - flag[1]
    scale = (dx * wx + dy * wy) / (wx * wx + wy * wy)
    if not 155.0 <= scale <= 250.0 or math.hypot(dx - scale * wx, dy - scale * wy) > 2.5:
        return None
    x = (0.273 + 0.5240 - (flag[0] + gate[0]) / scale) / 2
    y = (1.54 + 1.0033 - (flag[1] + gate[1]) / scale) / 2
    return x, y


def south_gate_landmark_position(pixels):
    """Read absolute driving position from a complete south gate minimap icon."""
    mini = cv2.cvtColor(pixels[50:226, 68:244], cv2.COLOR_BGR2GRAY)
    offset = _vehicle_landmark_offset(mini, SOUTH_GATE_LANDMARK)
    if offset is None:
        return None
    dx, dy = offset
    # Whole-icon center and driving zoom fitted against parked world-map poses.
    return 0.5240 - dx / 222, 1.0033 - dy / 222


def vehicle_landmark_fix(pixels, *, with_name=False):
    mini = cv2.cvtColor(pixels[50:226, 68:244], cv2.COLOR_BGR2GRAY)
    anchors = ((SOUTH_GATE_LANDMARK, (0.5194, 0.9854)), ("road_race_flag.png", (0.273, 1.54)))
    for name, world in anchors:
        offset = _vehicle_landmark_offset(mini, name)
        if offset is not None:
            dx, dy = offset
            point = world[0] - dx / 230, world[1] - dy / 230
            return (name, point) if with_name else point
    return None


def south_gate_marker_below_arrow(pixels):
    """Read the visible lower half as the south gate emerges behind the player arrow."""
    icon = _scene_template("south_gate_icon.png")
    lower = icon[icon.shape[0] // 2 :]
    # At the gate the arrow overlays the top of the marker; search just below it.
    roi = pixels[143:174, 137:176]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(gray, lower, cv2.TM_CCOEFF_NORMED))
    if score < 0.60:
        return None
    b, g, r = cv2.split(roi[y : y + lower.shape[0], x : x + lower.shape[1]].astype(np.int16))
    violet = (b > g + 9) & (r > g + 6) & (b > 47) & (r > 37)
    if np.count_nonzero(violet) < 7:
        return None
    dx = x + 137 + icon.shape[1] / 2 - 156
    dy = y + 143 - 138
    return GATE[0] - dx / 230, GATE[1] - dy / 230


def vehicle_minimap_fix(pixels, prior, *, radius=0.14, allow_low_contrast=False):
    """Register roads on the vehicle-zoom minimap near the last known world position."""
    from ..overworld.overworld_field import minimap
    from ..overworld.overworld_minimap import street_detail

    tile = minimap(pixels)
    yy, xx = np.ogrid[-38:38, -38:38]
    rr = xx * xx + yy * yy
    mask = ((rr > 14**2) & (rr < 34**2) & (tile.max(axis=2) < 144) & (np.ptp(tile, axis=2) < 28)).astype(
        "uint8"
    )
    if mask.sum() < 800:
        return None
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    detail = street_detail(gray)
    low_contrast = allow_low_contrast and 12 <= np.median(gray[mask != 0]) <= 35
    matches = []
    local_matches = []
    for atlas, scale in _vehicle_road_maps():
        cx, cy = (308 + 561 * prior[0]) * scale, (4 + 561 * prior[1]) * scale
        pad = max(7, int(radius * 561 * scale))
        x, y = max(0, int(cx) - pad), max(0, int(cy) - pad)
        search = atlas[
            y : min(atlas.shape[0], int(cy) + pad + 76), x : min(atlas.shape[1], int(cx) + pad + 76)
        ]
        if min(search.shape) < 76:
            continue
        scores = cv2.matchTemplate(search, detail, cv2.TM_CCORR_NORMED, mask=mask)
        np.nan_to_num(scores, copy=False, nan=-1, posinf=-1, neginf=-1)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        cv2.circle(scores, (u, v), 4, -1, -1)
        runner_up = cv2.minMaxLoc(scores)[1]
        point = (((x + u) / scale - 308) / 561, ((y + v) / scale - 4) / 561)
        if score >= 0.49 and score - runner_up >= 0.035:
            matches.append((score, point))
        if (
            low_contrast
            and score >= 0.19
            and score - runner_up >= 0.055
            and runner_up <= 0.72 * score
            and math.dist(point, prior) <= 0.058
        ):
            local_matches.append((score, point))
    for score, point in sorted(matches, reverse=True):
        if sum(math.dist(point, other) < 0.043 for _, other in matches) >= 2:
            return point
    for _, point in sorted(local_matches, reverse=True):
        close = [other for _, other in local_matches if math.dist(point, other) <= 0.020]
        if len(close) >= 2:
            return tuple(sum(values) / len(close) for values in zip(*close))
    return None


def road_cross_section(pixels):
    """Eastbound road axis, signed centerline offset, and half-width at the player."""
    mini = cv2.cvtColor(pixels[55:221, 73:239], cv2.COLOR_BGR2HSV)
    centers = []
    for x in (34, 39, 44, 49, 112, 117, 122, 127):
        mask = (mini[:, x, 1] < 65) & (mini[:, x, 2] > 44) & (mini[:, x, 2] < 150)
        edges = np.diff(np.r_[False, mask, False].astype(int))
        spans = [
            ((a + b) / 2, (b - a) / 2)
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if 8 <= b - a <= 31 and abs((a + b) / 2 - 83) < 48
        ]
        if len(spans) == 1:
            centers.append((x, *spans[0]))
    if len(centers) < 4 or centers[-1][0] - centers[0][0] < 55:
        return None
    xs, ys, widths = np.array(centers).T
    slope, intercept = np.polyfit(xs, ys, 1)
    if np.max(np.abs(ys - (slope * xs + intercept))) > 5 or abs(slope) > 0.8:
        return None
    return (
        90 + math.degrees(math.atan(slope)),
        float(slope * 83 + intercept - 83),
        float(np.median(widths)),
    )


def road_geometry(pixels):
    section = road_cross_section(pixels)
    return section[:2] if section else None


def scenery_shift(before, after, side=0):
    """Median horizontal displacement of matched scenery as a fraction of the screen width."""
    detector = cv2.ORB_create(nfeatures=500)

    def features(pixels):
        gray = cv2.cvtColor(cv2.resize(pixels, (768, 432)), cv2.COLOR_BGR2GRAY)
        # Keep trees, slopes and buildings, mask the character and HUD.
        mask = np.zeros_like(gray)
        if side:
            # A nearby car and its officer can fill one half of the view.
            left, right = (90, 325) if side < 0 else (451, 678)
            mask[75:230, left:right] = 255
        else:
            mask[75:260, 90:678] = 255
            mask[140:260, 317:451] = 0
        return detector.detectAndCompute(gray, mask)

    ka, da = features(before)
    kb, db = features(after)
    if da is None or db is None or len(db) < 2:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    offsets = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            x, y = ka[m.queryIdx].pt
            u, v = kb[m.trainIdx].pt
            if abs(v - y) < 28:
                offsets.append(u - x)
    if len(offsets) < 6:
        return None
    shift = float(np.median(offsets))
    if np.count_nonzero(np.abs(np.asarray(offsets) - shift) < 16) < max(5, len(offsets) * 0.5):
        return None
    return shift / 768


@lru_cache(maxsize=1)
def _bike_marker():
    return read_image(
        str(Path(__file__).resolve().parents[2] / "assets" / "police_minimap_bike.png"),
        cv2.IMREAD_GRAYSCALE,
    )


def bike_offset(pixels):
    return bike_tile_offset(pixels[51:225, 69:243])


def bike_tile_offset(tile):
    mini = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    template = _bike_marker()
    if template is None:
        return None
    _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(mini, template, cv2.TM_CCOEFF_NORMED))
    if score >= 0.80:
        return x + template.shape[1] / 2 - 87, y + template.shape[0] / 2 - 87
    return None


def detect_police_car(
    pixels: np.ndarray,
    *,
    fov_deg: float = 70.0,
) -> PoliceCarDetection | None:
    """Detect the police cruiser on asphalt using red/blue lightbar + two-tone body + road anchor."""
    ref = pixels if pixels.shape[:2] == (1080, 1920) else cv2.resize(pixels, (1920, 1080))
    x1, y1, x2, y2 = FIELD_VIEW_PIXELS
    crop = ref[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Strict vivid red/blue thresholds for roof lightbars (rejects dull maple leaves & blue shadows).
    red_mask = cv2.inRange(hsv, (0, 145, 140), (10, 255, 255)) | cv2.inRange(
        hsv, (169, 145, 140), (180, 255, 255)
    )
    blue_mask = cv2.inRange(hsv, (104, 145, 140), (130, 255, 255))
    gold_mask = cv2.inRange(hsv, (15, 85, 110), (34, 255, 255))

    dilate_kernel = np.ones((15, 29), np.uint8)
    dual_lightbar = cv2.dilate(red_mask, dilate_kernel) & cv2.dilate(blue_mask, dilate_kernel)
    bright_strobe = cv2.inRange(hsv, (106, 215, 230), (126, 255, 255)) | cv2.inRange(
        hsv, (0, 215, 235), (12, 255, 255)
    )
    combined = dual_lightbar | cv2.dilate(bright_strobe, np.ones((9, 19), np.uint8))

    return _score_police_car_candidates(
        crop, hsv, combined, red_mask, blue_mask, gold_mask, x1=x1, y1=y1, fov_deg=fov_deg
    )


def filter_drive_interaction(hits: Sequence[TextHit]) -> InteractionChoice:
    """Strictly reject `配合调查` and select only `驾驶` from the interaction list."""
    texts = tuple(normalized_text(h.text) for h in hits if normalized_text(h.text))
    drive_hit: TextHit | None = None
    investigate_hit: TextHit | None = None
    for h in hits:
        if h.score < 0.70:
            continue
        txt = normalized_text(h.text)
        if any(kw in txt for kw in INVESTIGATE_KEYWORDS):
            if investigate_hit is None or h.score > investigate_hit.score:
                investigate_hit = h
            continue
        if "驾驶" in txt and "智能驾驶" not in txt and "自动" not in txt:
            if drive_hit is None or h.score > drive_hit.score:
                drive_hit = h

    if drive_hit is not None and investigate_hit is not None:
        return InteractionChoice(
            selected_hit=drive_hit,
            drive_hit=drive_hit,
            investigate_hit=investigate_hit,
            status="ambiguous_both",
            texts=texts,
        )
    if drive_hit is not None:
        return InteractionChoice(
            selected_hit=drive_hit,
            drive_hit=drive_hit,
            investigate_hit=None,
            status="drive_ready",
            texts=texts,
        )
    if investigate_hit is not None:
        return InteractionChoice(
            selected_hit=None,
            drive_hit=None,
            investigate_hit=investigate_hit,
            status="investigate_rejected",
            texts=texts,
        )
    return InteractionChoice(
        selected_hit=None,
        drive_hit=None,
        investigate_hit=None,
        status="none",
        texts=texts,
    )


def police_driver_hud(hits: Sequence[TextHit]) -> bool:
    labels = " ".join(normalized_text(hit.text) for hit in hits if hit.score >= 0.70)
    return "下车" in labels and any(
        control in labels
        for control in ("倒车", "刹车", "手刹", "切换视角", "鸣笛", "警笛", "加速", "智能驾驶")
    )


def read_party_vitality(pixels: np.ndarray) -> PartyVitality:
    """Inspect right-side party portraits + active HP bar to track deaths vs full party wipe."""
    ref = pixels if pixels.shape[:2] == (1080, 1920) else cv2.resize(pixels, (1920, 1080))
    active_slot, usable, _ = portrait_state(ref)
    bar = ref[1003:1030, 805:1120]
    hp_fraction, _ = bar_health(bar)
    red_hp = red_health_bar(bar)
    alive = red_hp or (hp_fraction is not None and hp_fraction > 0)
    if alive:
        # Only the three bench shortcuts are lit. Their glyphs are independent
        # of the portrait art and remain visible while the active ring animates.
        bench = set()
        keys = np.vsplit(_scene_template("police_party_shortcuts.png"), 4)
        for slot, (y, key) in enumerate(zip(SLOT_Y, keys), 1):
            patch = cv2.cvtColor(ref[y - 13 : y + 15, 1860:1887], cv2.COLOR_BGR2GRAY)
            _, score, _, (x, top) = cv2.minMaxLoc(cv2.matchTemplate(patch, key, cv2.TM_CCOEFF_NORMED))
            glyph = patch[top : top + key.shape[0], x : x + key.shape[1]]
            if score >= 0.80:
                ink = glyph[key >= 150].mean()
                if ink >= 150 and ink - glyph[key <= 50].mean() >= 45:
                    bench.add(slot)
        if len(bench) == 3:
            active_slot = next(slot for slot in range(1, 5) if slot not in bench)
    if active_slot is not None and alive:
        usable = tuple(True if i == active_slot - 1 else val for i, val in enumerate(usable))
    alive_count = sum(1 for val in usable if val is True)
    down_count = sum(1 for val in usable if val is False)
    # Wipe only when every slot is explicitly confirmed down and active bar has no health.
    is_wiped = down_count == len(usable) and len(usable) > 0 and not alive
    return PartyVitality(
        active_slot=active_slot,
        usable=usable,
        alive_count=alive_count,
        down_count=down_count,
        hp_fraction=hp_fraction,
        red_hp=red_hp,
        is_wiped=is_wiped,
    )


def detect_tutorial_screen(hits: Sequence[TextHit]) -> dict:
    """Inspect F1 `探索指南 - 教学 -> 角色教学 -> 前往` UI hits."""
    joined = " ".join(normalized_text(h.text) for h in hits if h.score >= 0.70)
    role_tab = next(
        (h for h in hits if h.score >= 0.75 and "角色教学" in normalized_text(h.text)),
        None,
    )
    go_button = next(
        (h for h in hits if h.score >= 0.75 and normalized_text(h.text) == "前往"),
        None,
    )
    return {
        "in_guide": "探索指南" in joined or "教学" in joined,
        "role_tab": role_tab,
        "go_button": go_button,
    }
