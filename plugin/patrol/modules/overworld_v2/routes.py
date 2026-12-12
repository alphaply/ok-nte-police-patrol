from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

Point = tuple[float, float]
Terrain = Literal["road", "water_crossing", "courtyard"]
DEMO_CIRCUIT_REVISION = "camp-doorstep-20261212-41"
CAMP_SOUTHEAST_BAY = (0.609, 0.659)
CAMP_NORTHEAST_BAY = (0.661, 0.447)
# The manual replay stopped on the approach at 05:45, selected R at the
# wooden crates at 05:49 and backed past the bend sign to the fenced lane.
CAMP_NORTHWEST_APPROACH = (0.454, 0.402)
CAMP_NORTHWEST_PIVOT = (0.412, 0.398)
CAMP_NORTHWEST_BAY = (0.427, 0.352)
# Three completed west-row drives passed east of the sign before turning west.
CAMP_NORTHWEST_EXIT = (0.447, 0.390)
CAMP_RAMP_TURN = (0.394, 0.577)
CAMP_RAMP_CREST = (0.477, 0.576)
CAMP_SOUTH_RAMP_CREST = (0.539, 0.603)
CAMP_SOUTH_ROCK_OUTSIDE = (0.439, 0.654)
CAMP_SOUTH_ROCK_EXIT = (0.458, 0.660)
# The southern opening is visible on the left at 05:04 in the demonstration.
# Follow the dirt lane around the raised platform and approach the opening facing north.
# Follow the dirt past the brick corner at (.492,.661), then finish turning
# before the slope. Further south, the building and utility pole obstruct the arc.
CAMP_SOUTH_RAMP_BEND = (
    (0.474, 0.653),
    (0.493, 0.651),
    (0.513, 0.645),
    (0.523, 0.644),
    (0.530, 0.643),
    (0.534, 0.641),
    (0.538, 0.639),
)
CAMP_SOUTH_RAMP_STRAIGHT = ((0.540, 0.635), (0.540, 0.622), CAMP_SOUTH_RAMP_CREST)
CAMP_SOUTH_RAMP = (
    (0.391, 0.597),
    (0.406, 0.623),
    (0.426, 0.645),
    CAMP_SOUTH_ROCK_OUTSIDE,
    CAMP_SOUTH_ROCK_EXIT,
    *CAMP_SOUTH_RAMP_BEND,
    *CAMP_SOUTH_RAMP_STRAIGHT,
    (0.539, 0.582),
    (0.532, 0.561),
    (0.516, 0.540),
    (0.503, 0.525),
)
# Nose directions during the three intentional reverses at 05:10, 05:30 and 05:49.
CAMP_REVERSE_BAYS = {CAMP_SOUTHEAST_BAY: 348.0, CAMP_NORTHEAST_BAY: 281.0, CAMP_NORTHWEST_BAY: 188.0}


def atlas(x: float, y: float) -> Point:
    """Translate north-up reference atlas pixels into normalized world-map fractions."""
    return ((x - 41) / 618, (y - 38) / 618)


GATE: Point = atlas(362, 647)


@dataclass(frozen=True)
class SpeedProfile:
    """Pulse-throttle duty cycle parameters for a route leg."""

    cruise_throttle_sec: float
    cruise_coast_sec: float
    steer_gain: float = 1.0

    @property
    def cycle_sec(self) -> float:
        return self.cruise_throttle_sec + self.cruise_coast_sec


@dataclass(frozen=True)
class RouteLeg:
    """Single patrol leg with terrain classification, speed profile, and atlas waypoints."""

    index: int
    from_name: str
    to_name: str
    terrain: Terrain
    points: tuple[Point, ...]
    speed_profile: SpeedProfile

    @property
    def start(self) -> Point:
        return self.points[0]

    @property
    def end(self) -> Point:
        return self.points[-1]

    @property
    def length(self) -> float:
        return sum(distance(a, b) for a, b in zip(self.points, self.points[1:]))

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "from": self.from_name,
            "to": self.to_name,
            "terrain": self.terrain,
            "points": [list(p) for p in self.points],
            "length": round(self.length, 5),
            "speed_profile": {
                "cruise_throttle_sec": self.speed_profile.cruise_throttle_sec,
                "cruise_coast_sec": self.speed_profile.cruise_coast_sec,
                "steer_gain": self.speed_profile.steer_gain,
            },
        }


# Ordered centerlines in north-up atlas pixels. The left fork remains part of
# the approach to the central buildings; the old western perimeter is omitted.
MAIN_ROUTE: tuple[tuple[str, Terrain, tuple[tuple[int, int], ...]], ...] = (
    (
        "营房西侧南口",
        "road",
        (
            (351, 619),
            (324, 603),
            (315, 589),
            (314, 558),
            (310, 554),
            (302, 539),
            (281, 521),
            (255, 510),
            (230, 497),
        ),
    ),
    (
        "营房西北路口",
        "road",
        (
            (231, 476),
            (205, 418),
            (203, 395),
            (211, 319),
            (225, 251),
            (245, 230),
            (264, 220),
        ),
    ),
    (
        "北侧横切入口",
        "road",
        (
            (286, 213),
            (315, 210),
            (333, 202),
            (365, 181),
            (383, 199),
            (407, 204),
        ),
    ),
    ("东北斜桥前弯", "water_crossing", ((453, 190), (479, 188), (503, 188), (530, 166))),
    ("东北斜桥东岸", "road", ((552, 198), (565, 225), (583, 260), (596, 287), (601, 302))),
    (
        "东南桥东口",
        "road",
        (
            (607, 332),
            (605, 340),
            (607, 367),
            (608, 393),
            (592, 432),
            (583, 459),
            (572, 470),
            (558, 476),
        ),
    ),
    ("东南桥西口", "road", ((551, 479), (516, 480), (476, 482), (471, 480))),
    (
        "中央南入口",
        "road",
        (
            (444, 482),
            (423, 493),
            (392, 495),
            (378, 502),
            (371, 507),
            (353, 522),
            (333, 530),
            (327, 530),
            (324, 527),
            (324, 512),
            (329, 510),
        ),
    ),
    (
        "中央东南排",
        "courtyard",
        (
            (324, 506),
            (323, 462),
            (323, 453),
            (331, 447),
            (354, 440),
            (391, 437),
            (405, 431),
            (417, 425),
        ),
    ),
    (
        "中央东北角",
        "courtyard",
        (
            (418, 395),
            (422, 370),
            (421, 319),
            (421, 309),
            (416, 303),
        ),
    ),
    (
        "中央西北角",
        "courtyard",
        (
            (341, 291),
            (305, 279),
        ),
    ),
    (
        "中央西排",
        "courtyard",
        (
            (300, 285),
            (288, 319),
            (287, 329),
            (289, 366),
            (279, 412),
        ),
    ),
    (
        "中央内院",
        "courtyard",
        (
            (315, 411),
            (323, 395),
            (334, 396),
            (356, 397),
            (356, 351),
        ),
    ),
)
NORTHEAST_BRIDGE_ENTRY = atlas(565, 225)
CAMP_NORTHEAST_BRIDGE_STOP = (0.860, 0.307)
NORTHEAST_BRIDGE_EXIT = atlas(601, 302)
NORTHEAST_BRIDGE_DECK = {NORTHEAST_BRIDGE_ENTRY, atlas(583, 260), atlas(596, 287), NORTHEAST_BRIDGE_EXIT}
SOUTHEAST_BRIDGE_ENTRY = atlas(551, 479)
SOUTHEAST_BRIDGE_EXIT = atlas(471, 480)
SOUTHEAST_BRIDGE_DECK = {SOUTHEAST_BRIDGE_ENTRY, atlas(516, 480), atlas(476, 482), SOUTHEAST_BRIDGE_EXIT}
BRIDGE_MARKERS = {
    NORTHEAST_BRIDGE_ENTRY: "东北斜桥入口",
    NORTHEAST_BRIDGE_EXIT: "东北斜桥驶出",
    SOUTHEAST_BRIDGE_ENTRY: "东南桥东端入口",
    SOUTHEAST_BRIDGE_EXIT: "东南桥西端驶出",
}
CAMP_BRIDGE_MARKERS = {
    (CAMP_NORTHEAST_BRIDGE_STOP if point == NORTHEAST_BRIDGE_ENTRY else point): label
    for point, label in BRIDGE_MARKERS.items()
}
SOUTHEAST_BRIDGE_APPROACH = atlas(558, 476)
BRIDGE_POINTS = NORTHEAST_BRIDGE_DECK | SOUTHEAST_BRIDGE_DECK | {CAMP_NORTHEAST_BRIDGE_STOP}
EAST_BANK_BRIDGE_TURN = atlas(583, 459)


def speed_profile_for_terrain(
    terrain: Terrain,
    *,
    cruise_throttle_sec: float = 0.28,
    cruise_coast_sec: float = 0.22,
) -> SpeedProfile:
    """Derive a terrain-adapted pulse-throttle profile from base cruise settings."""
    if terrain == "water_crossing":
        return SpeedProfile(
            cruise_throttle_sec=round(min(0.65, cruise_throttle_sec * 1.30), 3),
            cruise_coast_sec=round(max(0.08, cruise_coast_sec * 0.65), 3),
            steer_gain=0.85,
        )
    if terrain == "courtyard":
        return SpeedProfile(
            cruise_throttle_sec=round(max(0.14, cruise_throttle_sec * 0.80), 3),
            cruise_coast_sec=round(min(0.50, cruise_coast_sec * 1.18), 3),
            steer_gain=1.15,
        )
    return SpeedProfile(
        cruise_throttle_sec=round(cruise_throttle_sec, 3),
        cruise_coast_sec=round(cruise_coast_sec, 3),
        steer_gain=1.0,
    )


def build_route(
    *,
    include_northwest: bool = False,
    cruise_throttle_sec: float = 0.28,
    cruise_coast_sec: float = 0.22,
) -> list[RouteLeg]:
    """Build the current route. Older callers may still pass include_northwest."""
    start_name = "南门"
    start_point = GATE
    legs: list[RouteLeg] = []
    for index, (end_name, terrain, bends) in enumerate(MAIN_ROUTE, start=1):
        points = (start_point, *(atlas(x, y) for x, y in bends))
        profile = speed_profile_for_terrain(
            terrain,
            cruise_throttle_sec=cruise_throttle_sec,
            cruise_coast_sec=cruise_coast_sec,
        )
        legs.append(
            RouteLeg(
                index=index,
                from_name=start_name,
                to_name=end_name,
                terrain=terrain,
                points=points,
                speed_profile=profile,
            )
        )
        start_name = end_name
        start_point = points[-1]
    return legs


def build_demo_route(*, cruise_throttle_sec=0.28, cruise_coast_sec=0.22) -> list[RouteLeg]:
    from .parking import DOORSTEP

    original = build_route(cruise_throttle_sec=cruise_throttle_sec, cruise_coast_sec=cruise_coast_sec)
    legs = []

    def add(label, points, terrain="road"):
        start = legs[-1].end if legs else DOORSTEP.point
        name = legs[-1].to_name if legs else "示范门口"
        speed = speed_profile_for_terrain(
            terrain, cruise_throttle_sec=cruise_throttle_sec, cruise_coast_sec=cruise_coast_sec
        )
        legs.append(RouteLeg(len(legs) + 1, name, label, terrain, (start, *points), speed))

    def road(label, pixels):
        # Actual gray road inside the 561 px camp square of police_camp_road_map.png.
        add(label, [(x / 561.0, y / 561.0) for x, y in pixels])

    add("西南岔口", original[0].points[1:])
    road(
        "西南营房外侧",
        ((148, 444), (140, 462), (125, 482), (99, 480), (87, 477), (80, 471), (75, 451), (72, 427)),
    )
    road(
        "西侧外环路口",
        (
            (57, 420),
            (33, 419),
            (35, 395),
            (23, 378),
            (23, 370),
            (32, 361),
            (30, 335),
            (38, 325),
            (37, 306),
            (31, 298),
            (34, 265),
            (38, 256),
            (58, 236),
        ),
    )
    road(
        "北侧外环顶端",
        (
            (40, 198),
            (37, 164),
            (44, 146),
            (59, 130),
            (60, 100),
            (67, 86),
            (98, 86),
            (124, 72),
            (167, 68),
            (198, 56),
            (241, 51),
            (282, 50),
            (308, 50),
            (322, 56),
            (332, 66),
        ),
    )
    road(
        "北路向西折返",
        (
            (332, 81),
            (304, 109),
            (276, 105),
            (266, 110),
            (248, 110),
            (236, 103),
            (213, 108),
            (198, 99),
            (175, 99),
            (127, 112),
        ),
    )
    # On the southbound ridge the dirt is to the driver's right (west).
    # The previous straight grazed the grass and tree at (.18,.30).
    road(
        "西侧内环低口",
        (
            (118, 111),
            (107, 118),
            (98, 127),
            (87, 144),
            (82, 160),
            (80, 175),
            (79, 192),
            (73, 234),
            (79, 244),
            (75, 279),
            (100, 304),
            (106, 322),
            (106, 336),
        ),
    )
    road(
        "北侧浅滩入口",
        (
            (127, 316),
            (145, 309),
            (153, 282),
            (156, 252),
            (165, 224),
            (166, 204),
            (166, 191),
            (191, 167),
            (221, 157),
            (252, 154),
            (288, 129),
            (322, 152),
            (328, 160),
        ),
    )
    # The 03:21–03:58 video crosses the shallows eastward, then bends southeast
    # on the high bank. The northern tip of the sketch is above the filmed turn.
    add(
        "东北斜桥前弯",
        [(0.627, 0.266), (0.674, 0.245), (0.713, 0.241), (0.752, 0.240), (0.776, 0.241), (0.798, 0.244)],
        "water_crossing",
    )
    # The demonstration stopped on the painted bridge deck to the left of the
    # traffic drums. Rounds 4 and 6 hit the right-hand stack near (.848,.313).
    add("东北斜桥东岸", [(0.830, 0.252), CAMP_NORTHEAST_BRIDGE_STOP, *original[4].points[3:]])
    for leg in original[5:7]:
        add(leg.to_name, leg.points[1:], leg.terrain)
    # Both clear passes entered this gate facing 1–4° on the painted lane.
    # The old final eastward kink pointed the car 51° into the right fence.
    south = original[7]
    add(south.to_name, [*south.points[1:9], (0.457, 0.790), (0.456, 0.777), (0.459, 0.757)], south.terrain)
    # Clear the projecting red wall before steering east. The player turned
    # from north through 25°, 38° and 66°, then used the straight at ~82°.
    add(
        "中央东南排",
        [
            (0.460, 0.745),
            (0.461, 0.717),
            (0.461, 0.694),
            (0.463, 0.675),
            (0.471, 0.659),
            (0.481, 0.651),
            (0.497, 0.644),
            (0.519, 0.642),
            (0.545, 0.642),
            (0.566, 0.645),
            (0.588, 0.641),
            (0.602, 0.634),
            (0.602, 0.617),
            CAMP_SOUTHEAST_BAY,
        ],
        "courtyard",
    )
    # Pass the red building on the dirt between the left rubble (.604,.451)
    # and the right verge (.624,.460). Turn west only after clearing both.
    add(
        "中央东北角",
        [
            (0.611, 0.609),
            (0.610, 0.552),
            (0.611, 0.498),
            (0.6115, 0.472),
            (0.6165, 0.443),
            (0.613, 0.432),
            (0.603, 0.430),
            CAMP_NORTHEAST_BAY,
        ],
        "courtyard",
    )
    # Leaving the reverse bay, the demonstration stayed on the right half of
    # the westbound dirt lane until the rubble and wooden post were behind it.
    add(
        "中央西北角",
        [
            (0.648, 0.444),
            (0.635, 0.440),
            (0.621, 0.436),
            (0.606, 0.432),
            (0.588, 0.427),
            (0.560, 0.422),
            (0.508, 0.414),
            # Stay on the dirt south of the bend sign before turning at the crates.
            CAMP_NORTHWEST_APPROACH,
            (0.436, 0.402),
            (0.425, 0.401),
            (0.417, 0.400),
            CAMP_NORTHWEST_PIVOT,
            CAMP_NORTHWEST_BAY,
        ],
        "courtyard",
    )
    # After leaving the rubble, the player drove south along the west row.
    # Keep the west row clear of the fence rubble, then follow the dirt road
    # around the platform. The southern concrete entrance is climbed facing north.
    add(
        "中央西排",
        [
            CAMP_NORTHWEST_EXIT,
            (0.426, 0.402),
            (0.416, 0.416),
            (0.407, 0.430),
            (0.399, 0.448),
            (0.395, 0.471),
            (0.397, 0.495),
            (0.399, 0.519),
            (0.397, 0.541),
            (0.395, 0.561),
            CAMP_RAMP_TURN,
        ],
        "courtyard",
    )
    add("南侧水泥坡及中央停车位", [*CAMP_SOUTH_RAMP, (0.49757, 0.50243)], "courtyard")
    return legs


def distance(a: Point, b: Point) -> float:
    """Euclidean distance between two atlas coordinates."""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def bearing_rad(a: Point, b: Point) -> float:
    """North-up bearing in radians from `a` to `b` (0 = North, +pi/2 = East)."""
    return math.atan2(b[0] - a[0], -(b[1] - a[1]))


def bearing_deg(a: Point, b: Point) -> float:
    """North-up bearing in degrees in (-180, 180] from `a` to `b`."""
    deg = math.degrees(bearing_rad(a, b))
    return ((deg + 180.0) % 360.0) - 180.0


def angle_diff_deg(target_deg: float, current_deg: float) -> float:
    """Signed shortest angular offset in [-180, 180] from `current_deg` to `target_deg`."""
    return ((target_deg - current_deg + 180.0) % 360.0) - 180.0


def segment_progress(point: Point, start: Point, end: Point) -> dict:
    """Project `point` onto segment `start -> end` and report progress and deviation."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq <= 1e-12:
        dist = distance(point, start)
        return {
            "t_raw": 0.0,
            "t_clamped": 0.0,
            "closest": start,
            "deviation": dist,
            "remaining": dist,
        }
    t_raw = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / seg_len_sq
    t_clamped = max(0.0, min(1.0, t_raw))
    closest = (start[0] + dx * t_clamped, start[1] + dy * t_clamped)
    return {
        "t_raw": t_raw,
        "t_clamped": t_clamped,
        "closest": closest,
        "deviation": distance(point, closest),
        "remaining": distance(point, end),
    }


def path_progress(point: Point, waypoints: Sequence[Point]) -> dict:
    """Locate `point` along a polyline of waypoints and compute remaining distance."""
    if len(waypoints) < 2:
        dist = distance(point, waypoints[0]) if waypoints else 0.0
        return {
            "segment_index": 0,
            "t": 0.0,
            "deviation": dist,
            "completed_length": 0.0,
            "remaining_length": dist,
            "total_length": 0.0,
            "fraction": 1.0 if not waypoints else 0.0,
        }
    seg_lengths = [distance(a, b) for a, b in zip(waypoints, waypoints[1:])]
    total_length = sum(seg_lengths)
    best_index = 0
    best_proj = None
    for idx, (a, b) in enumerate(zip(waypoints, waypoints[1:])):
        proj = segment_progress(point, a, b)
        if best_proj is None or proj["deviation"] < best_proj["deviation"]:
            best_proj = proj
            best_index = idx
    assert best_proj is not None
    completed = sum(seg_lengths[:best_index]) + seg_lengths[best_index] * best_proj["t_clamped"]
    remaining = max(0.0, total_length - completed)
    fraction = completed / total_length if total_length > 1e-12 else 1.0
    return {
        "segment_index": best_index,
        "t": best_proj["t_clamped"],
        "deviation": best_proj["deviation"],
        "completed_length": completed,
        "remaining_length": remaining,
        "total_length": total_length,
        "fraction": fraction,
    }
