import math

import cv2
import numpy as np

from .overworld_landmarks import atlas
from .overworld_navigation import locate

BRIDGE_ENDS = {atlas(x, y) for x, y in ((470, 479), (548, 479), (589, 282), (565, 225))}
# Edges of the reference map square are 1030 px apart at the fixed map zoom.
ANCHORS = (
    ("south_gate_road", (515.5, 921.5)),
    ("center", (473, 495)),
    ("southwest", (204, 769)),
    ("southeast", (769, 794)),
    ("northwest", (275, 258)),
)


def arrow(pixels, center, *, refine_north=False):
    x, y = center
    area = pixels[y - 30 : y + 30, x - 30 : x + 30]
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    for low, high in (((14, 36, 217), (37, 180, 255)), ((10, 35, 175), (45, 235, 255))):
        bearing = arrow_mask(cv2.inRange(hsv, low, high), refine_north=refine_north)
        if bearing is not None:
            return bearing
    return None


def arrow_mask(mask, *, refine_north=False):
    approximation = cv2.CHAIN_APPROX_NONE if refine_north else cv2.CHAIN_APPROX_SIMPLE
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, approximation)
    body = sorted(
        (c for c in contours if 100 <= cv2.contourArea(c) <= 450), key=cv2.contourArea, reverse=True
    )
    if not body:
        return None
    main = body[0]
    mid = np.array(cv2.minEnclosingCircle(main)[0])
    tails = [
        (c, np.array(cv2.minEnclosingCircle(c)[0])) for c in contours if 12 <= cv2.contourArea(c) <= 82
    ]
    tails = [(c, t) for c, t in tails if 7 < np.linalg.norm(mid - t) < 22]
    if len(tails) != 1:
        return None
    tail, tail_center = tails[0]
    diff = main.reshape(-1, 2) - tail_center
    dx, dy = diff[np.argmax(np.linalg.norm(diff, axis=1))]
    bearing = math.atan2(dx, -dy)
    if refine_north and abs(bearing) <= math.radians(22):
        # Use the whole rounded tip and the tail's area centroid. A single
        # compressed edge pixel can shift a 20 px lever arm several degrees.
        body_moments = cv2.moments(main)
        tail_moments = cv2.moments(tail)
        centroid = np.array([tail_moments[key] / tail_moments["m00"] for key in ("m10", "m01")])
        body_center = np.array([body_moments[key] / body_moments["m00"] for key in ("m10", "m01")])
        outline = main.reshape(-1, 2)
        projection = outline @ (body_center - centroid)
        tip = outline[projection >= np.percentile(projection, 92)].mean(axis=0)
        dx, dy = tip - centroid
        refined = math.atan2(dx, -dy)
        if abs(refined - bearing) <= math.radians(8):
            return refined
    return bearing


def direction_marker(pixels, center):
    x, y = center
    patch = cv2.cvtColor(pixels[y - 43 : y + 44, x - 43 : x + 44], cv2.COLOR_BGR2GRAY)
    circles = cv2.HoughCircles(
        patch, cv2.HOUGH_GRADIENT, 1, 22, param1=76, param2=21, minRadius=23, maxRadius=31
    )
    return circles is not None and any(math.hypot(cx - 43, cy - 43) < 14 for cx, cy, _ in circles[0])


def camp_fix(pixels):
    origins = []
    for name, (dx, dy) in ANCHORS:
        match = locate(pixels, name, (0, 0, 1920, 1080), minimum=0.87)
        if match:
            origins.append((match[0] - dx, match[1] - dy))
    if not origins or any(math.dist(origins[0], other) > 10 for other in origins[1:]):
        return None
    x, y = np.median(origins, axis=0)
    # On a freshly zoomed or dragged map the player need not be centered. Search
    # only inside the registered field and require the arrow's two-piece shape.
    left, top = max(120, round(x - 40)), max(74, round(y - 30))
    right, bottom = min(1780, round(x + 1080)), min(994, round(y + 1640))
    if right <= left or bottom <= top:
        return None
    area = pixels[top:bottom, left:right]
    mask = cv2.inRange(cv2.cvtColor(area, cv2.COLOR_BGR2HSV), (14, 36, 217), (37, 180, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for c in contours:
        if not 100 <= cv2.contourArea(c) <= 450:
            continue
        (cx, cy), _ = cv2.minEnclosingCircle(c)
        center = (round(cx + left), round(cy + top))
        bearing = arrow(pixels, center)
        if bearing is not None and not direction_marker(pixels, center):
            candidates.append((((center[0] - x) / 1030, (center[1] - y) / 1030), bearing))
    if len(candidates) == 1:
        point, bearing = candidates[0]
        return tuple(float(v) for v in point), bearing
    return None
