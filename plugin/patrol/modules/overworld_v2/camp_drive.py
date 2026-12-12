import asyncio
import math
import time
from collections import Counter
from dataclasses import replace

import cv2
import numpy as np

from ...combat.combat_capture import VideoTileSource
from ...common.account_guard import NOTICE_REGION, stop_if_account_in_use
from ...errors import TaskError
from ..overworld.overworld_navigation import reference
from ..overworld.overworld_patrol import arrow
from .doorstep import METER, MINIMAP, _position_fix
from .driving import (
    SOUTHEAST_BRIDGE_LEFT_CLEARANCE,
    CruiseResult,
    _bridge_line,
    recover_from_stuck,
)
from .routes import (
    BRIDGE_POINTS,
    CAMP_BRIDGE_MARKERS,
    CAMP_NORTHEAST_BAY,
    CAMP_NORTHEAST_BRIDGE_STOP,
    CAMP_NORTHWEST_APPROACH,
    CAMP_NORTHWEST_BAY,
    CAMP_NORTHWEST_EXIT,
    CAMP_NORTHWEST_PIVOT,
    CAMP_RAMP_CREST,
    CAMP_RAMP_TURN,
    CAMP_REVERSE_BAYS,
    CAMP_SOUTH_RAMP,
    CAMP_SOUTH_RAMP_BEND,
    CAMP_SOUTH_RAMP_CREST,
    CAMP_SOUTH_RAMP_STRAIGHT,
    CAMP_SOUTH_ROCK_EXIT,
    CAMP_SOUTH_ROCK_OUTSIDE,
    EAST_BANK_BRIDGE_TURN,
    NORTHEAST_BRIDGE_DECK,
    NORTHEAST_BRIDGE_ENTRY,
    NORTHEAST_BRIDGE_EXIT,
    SOUTHEAST_BRIDGE_APPROACH,
    SOUTHEAST_BRIDGE_ENTRY,
    SOUTHEAST_BRIDGE_EXIT,
    angle_diff_deg,
    bearing_deg,
    distance,
    path_progress,
    segment_progress,
)
from .speed_control import dashboard_kmh
from .vehicle_control import _brake_to_rest, vehicle_map_fix
from .vision import (
    DRIVE_HELP_ROI,
    cruiser_speed_band,
    police_driver_hud,
    police_driver_meter,
    vehicle_minimap_fix,
    vehicle_minimap_step,
)

# Repeated stationary HUD samples in the demonstration, snapped to its marked road.
# A point is visited only once on the ordered route, even when two branches meet.
WAIT_POINTS = {
    (3, 8),
    (4, 5),
    (4, 7),
    (4, 12),
    (7, 6),
    (7, 8),
    (7, 13),
    (9, 2),
    (10, 1),
    (11, 2),
    (12, 8),
    (13, 2),
    (13, 9),
    (14, 2),
}
WAIT_SECONDS = 6.0
NORTHWEST_STOP_RADIUS = 0.012
# Keep the rear east of the sign at (.432, .382) until it is inside the lane.
NORTHWEST_REVERSE_ENTRY = (0.446, 0.375)
# The 19:58 parked map placed the car on the grass beside the reverse bay.
NORTHWEST_EAST_SHOULDER = (0.4531, 0.3633)
# On the eastbound reverse the dirt is to the driver's right of the yellow brick wall.
NORTHEAST_REVERSE_ENTRY = (0.640, 0.443)
NORTHEAST_REVERSE_RUNUP = (0.632, 0.447)
# The north road and northeast crossing in the demonstration independently
# measured .00086–.00090 map units per km/h-second between stopped map fixes.
CAMP_UNITS_PER_KMH_SECOND = 0.00087
NORTH_RETURN_LANE_RADIUS = 0.027
NORTH_RETURN_REVERSE_SECONDS = (1.0, 1.5, 2.6, 3.8)
CAMP_REVERSE_LIMITS = ((0.90, 0.010), (1.6, 0.017), (2.5, 0.024), (3.5, 0.032), (4.5, 0.040))
SOUTHEAST_BRIDGE_AXIS = bearing_deg(SOUTHEAST_BRIDGE_ENTRY, SOUTHEAST_BRIDGE_EXIT)
NORTHEAST_BRIDGE_AXIS = bearing_deg(NORTHEAST_BRIDGE_ENTRY, NORTHEAST_BRIDGE_EXIT)
NORTHEAST_BRIDGE_LENGTH = distance(NORTHEAST_BRIDGE_ENTRY, NORTHEAST_BRIDGE_EXIT)


def driving_target(position, points, index, lookahead):
    start, end = points[index - 1 : index + 1]
    projection = segment_progress(position, start, end)
    anchor = projection["closest"]
    for target in points[index:]:
        length = distance(anchor, target)
        if length > lookahead:
            return tuple(a + (b - a) * lookahead / length for a, b in zip(anchor, target))
        lookahead -= length
        anchor = target
    return points[-1]


def passed_bend(point, start, end, following, radius):
    # The southern ramp runs due north. Its ordinary arrival radius starts on
    # the incline, where braking can strand the front axle. Cross the crest first.
    if end == CAMP_SOUTH_RAMP_CREST and point[1] > end[1]:
        return False
    if end in (CAMP_SOUTH_ROCK_OUTSIDE, CAMP_SOUTH_ROCK_EXIT):
        if end == CAMP_SOUTH_ROCK_EXIT and point[0] < 0.469 and point[1] < 0.653:
            return False
        if point[0] >= end[0] and 0.653 <= point[1] <= 0.682:
            # The eastbound car has passed this marker on the clear side.
            return True
    if distance(point, end) <= radius:
        return True
    here = segment_progress(point, start, end)
    if here["t_raw"] >= 1.0 and here["deviation"] <= radius * 1.5:
        return True
    if following is None:
        return False
    ahead = segment_progress(point, end, following)
    return (
        here["t_raw"] > 0.65
        and ahead["t_raw"] > 0.08
        and ahead["deviation"] < min(radius * 1.5, here["deviation"])
    )


def northeast_reverse_needs_runup(point, heading):
    x, y = point
    return x >= 0.638 and (
        x >= CAMP_NORTHEAST_BAY[0]
        or abs(y - CAMP_NORTHEAST_BAY[1]) > 0.014
        or abs(angle_diff_deg(CAMP_REVERSE_BAYS[CAMP_NORTHEAST_BAY], heading)) > 55.0
    )


def beyond_bridge_entrance(point, middle):
    deck = segment_progress(point, SOUTHEAST_BRIDGE_ENTRY, middle)
    return 0.0 < deck["t_raw"] <= 1.0 and deck["deviation"] <= 0.008


def northeast_bridge_guidance(point, heading):
    along, lateral, yaw, _ = _bridge_line(point, heading, NORTHEAST_BRIDGE_ENTRY, NORTHEAST_BRIDGE_EXIT)
    # Completed runs tracked just left of the axis past the traffic drums.
    trim = math.degrees(math.atan2(lateral + 0.003, 0.040))
    course = NORTHEAST_BRIDGE_AXIS - max(-10.0, min(10.0, trim))
    return along, course, abs(lateral) <= 0.013 and abs(yaw) <= 28.0


def southeast_bridge_course(point, *, reverse=False):
    along, lateral, _, _ = _bridge_line(
        point, SOUTHEAST_BRIDGE_AXIS, SOUTHEAST_BRIDGE_ENTRY, SOUTHEAST_BRIDGE_EXIT
    )
    # The rail prevents a car below the deck from moving back across its side.
    if reverse and along > 0.0 and abs(lateral) > 0.014:
        return SOUTHEAST_BRIDGE_AXIS
    if not reverse:
        # The westbound lane passes left of the barrels along the north rail.
        lateral += SOUTHEAST_BRIDGE_LEFT_CLEARANCE
    limit = 12.0 if along >= 0.0 else 20.0
    trim = max(-limit, min(limit, math.degrees(math.atan2(lateral, 0.040))))
    return SOUTHEAST_BRIDGE_AXIS + (trim if reverse else -trim)


def unsafe_bridge_entry(point, heading):
    along, lateral, yaw, _ = _bridge_line(point, heading, SOUTHEAST_BRIDGE_ENTRY, SOUTHEAST_BRIDGE_EXIT)
    return (along >= -0.012 and abs(lateral) > 0.010) or (along >= -0.003 and abs(yaw) > 45.0)


def on_northwest_east_shoulder(point):
    return point[0] > CAMP_NORTHWEST_BAY[0] + 0.022 and distance(point, NORTHWEST_EAST_SHOULDER) <= 0.012


def in_northwest_branch(point):
    x, y = CAMP_NORTHWEST_BAY
    return (
        abs(point[0] - x) <= 0.022
        and y - 0.016 <= point[1] <= y + 0.020
        or on_northwest_east_shoulder(point)
    )


class CampCar:
    def __init__(self, game, source, position, heading):
        self.game, self.source = game, source
        self.position, self.heading = position, heading
        self.waypoint = None
        self.pixels = np.zeros((1012, 1044, 3), np.uint8)
        self.last_road = 0.0
        self.peak = 0
        self.meter_relocalized = False
        self.reset_clock()

    def reset_clock(self):
        self.gray = None
        self.pending_heading = None
        self.heading_at = None
        self.observed_heading = None
        self.speed = 0.0
        self.yaw_rate = 0.0
        self.travel = 0.0
        self.previous = self.last_hud = self.last_speed = time.monotonic()

    def observe_heading(self, heading, dt, now):
        self.observed_heading = heading
        if heading is None:
            return 0.0
        change = angle_diff_deg(heading, self.heading)
        elapsed = max(dt, now - self.heading_at) if self.heading_at is not None else dt
        if abs(change) < max(20.0, min(60.0, elapsed * 140.0)):
            self.heading = heading
            self.heading_at = now
            self.pending_heading = None
            return change * dt / max(0.001, elapsed)
        previous = self.pending_heading
        self.pending_heading = (heading, now)
        # A collision can turn the nose in one frame. Keep filtering an isolated
        # jump, but accept a new direction observed in consecutive fresh frames.
        gap = now - previous[1] if previous else 0.0
        if (
            previous
            and 0.0 < gap <= 0.65
            and abs(angle_diff_deg(heading, previous[0])) <= max(10.0, min(35.0, gap * 125.0))
        ):
            self.heading = heading
            self.heading_at = now
            self.pending_heading = None
            self.yaw_rate = 0.0
        return 0.0

    async def measure(self, *, reverse=False):
        sample = await self.source.capture()
        now = time.monotonic()
        if sample is None:
            if now - self.previous > 2.5:
                raise TaskError("no_video", "营内驾驶画面停止更新", details={"position": self.position})
            return None
        for name, (x, y, w, h) in (("map", MINIMAP), ("speed", METER)):
            self.pixels[y : y + h, x : x + w] = sample.tile(name)
        band = cruiser_speed_band(self.pixels)
        kmh = dashboard_kmh(self.pixels, band)
        if kmh is not None:
            self.speed = float(kmh)
            self.peak = max(self.peak, kmh)
            self.last_speed = now
        elif now - self.last_speed > 0.65:
            self.speed = {"zero": 0.0, "1-9": 6.0, "10-19": 15.0, "20+": max(24.0, self.speed)}.get(
                band, self.speed
            )
        if kmh is not None or band != "unknown" or police_driver_meter(self.pixels):
            self.last_hud = now
            self.meter_relocalized = False
        if now - self.last_hud > 2.0:
            await self.game.input.release()
            hits = await self.game.texts(NOTICE_REGION, fresh=True)
            try:
                await stop_if_account_in_use(self.game, hits)
            except TaskError as error:
                error.details.update(
                    position=self.position,
                    scene=await self.game.capture_evidence(
                        f"camp_forced_logout_{time.time_ns()}", fresh=False, required=True
                    ),
                )
                raise
            # Passing foliage can obscure the translucent digits while the exit
            # and brake controls remain visible on the right of the same frame.
            if not self.meter_relocalized:
                for attempt in range(2):
                    if attempt:
                        await asyncio.sleep(0.25)
                    pixels = reference(await self.game.frame(fresh=True))
                    panel = cruiser_speed_band(pixels)
                    if (
                        panel != "unknown"
                        or dashboard_kmh(pixels, panel) is not None
                        or police_driver_meter(pixels)
                        or police_driver_hud(await self.game.texts(DRIVE_HELP_ROI, fresh=False))
                    ):
                        self.game.ctx.log("已在新画面确认驾驶位，停车校准后接回当前路段")
                        await self.relocalize()
                        self.meter_relocalized = True
                        return None
            evidence = await self.game.capture_evidence(
                f"camp_driver_hud_lost_{time.time_ns()}", fresh=False, required=True
            )
            raise TaskError(
                "overworld_v2_driver_hud_lost",
                "营内未能恢复驾驶仪表",
                details={"position": self.position, "evidence": evidence},
            )
        dt = min(1.2, now - self.previous)
        yaw = arrow(sample.tile("map"), (88, 88), refine_north=True)
        heading = None if yaw is None else math.degrees(yaw) % 360.0
        change = self.observe_heading(heading, dt, now)
        self.yaw_rate = 0.5 * self.yaw_rate + 0.5 * change / max(0.08, dt)
        radians = math.radians(self.heading - 0.5 * change + (180.0 if reverse else 0.0))
        forward = self.speed * CAMP_UNITS_PER_KMH_SECOND * dt
        dx, dy = forward * math.sin(radians), -forward * math.cos(radians)
        gray = cv2.cvtColor(sample.tile("map"), cv2.COLOR_BGR2GRAY)
        if self.gray is not None and forward > 0.0004:
            motion = vehicle_minimap_step(self.gray, gray, patrol=True, allow_sparse=True)
            if motion is not None:
                scale = 230.0 / max(177.0, 230.0 - max(self.speed - 20.0, 0.0))
                mx, my = motion * scale
                along = mx * math.sin(radians) - my * math.cos(radians)
                if (
                    0.3 * forward < along < 1.9 * forward
                    and math.hypot(mx - dx, my - dy) < 0.005 + 0.6 * forward
                ):
                    dx, dy = 0.4 * dx + 0.6 * mx, 0.4 * dy + 0.6 * my
        self.gray = gray
        self.previous = now
        pos = float(self.position[0] + dx), float(self.position[1] + dy)
        self.travel += math.hypot(dx, dy)
        if now - self.last_road >= 0.8:
            self.last_road = now
            fix = _position_fix(self.pixels, self.speed) if pos[1] > 0.76 else None
            if fix is None:
                fix = vehicle_minimap_fix(self.pixels, pos, radius=0.060, allow_low_contrast=True)
            if fix is not None and distance(fix, pos) < 0.040:
                pos = tuple(float(a + 0.28 * (b - a)) for a, b in zip(pos, fix))
        self.position = pos
        return band

    async def relocalize(self):
        await self.game.input.release()
        await _brake_to_rest(self.game, "Space")
        self.position, self.heading = await vehicle_map_fix(self.game)
        self.game.patrol_map_relocalizations += 1
        self.reset_clock()
        self.game.ctx.log(
            f"营内停车地图复核 {self.position[0]:.3f},{self.position[1]:.3f}，车头 {self.heading:.0f}°"
        )

    async def wait_at_stop(self, leg, index, *, allow_reverse_correction=True):
        await self.game.input.release()
        parked = await _brake_to_rest(self.game, "Space")
        started = time.monotonic()
        stop = {"leg": leg.index, "waypoint": index, "stopped_utc_epoch": time.time()}
        if leg.points[index] in CAMP_REVERSE_BAYS:
            stop["maneuver"] = "reverse"
        gray = cv2.cvtColor(parked[50:226, 68:244], cv2.COLOR_BGR2GRAY)
        step = (
            vehicle_minimap_step(self.gray, gray, patrol=True, allow_sparse=True)
            if self.gray is not None
            else None
        )
        if step is not None and math.hypot(*step) < 0.026:
            self.position = tuple(float(a + b) for a, b in zip(self.position, step))
        stop_labels = {
            CAMP_NORTHEAST_BAY: "camp_northeast_reverse",
            CAMP_NORTHWEST_BAY: "camp_northwest_reverse",
            CAMP_RAMP_CREST: "camp_ramp_crest",
            CAMP_SOUTH_RAMP_CREST: "camp_south_ramp_crest",
        }
        prefix = stop_labels.get(leg.points[index]) or {
            (9, 2): "camp_bridge_stop",
            (11, 2): "camp_bridge_stop",
            (14, 2): "camp_northbound_lane",
        }.get((leg.index, index))
        if prefix:
            # Read the map during the stationary pause already visible in the demonstration.
            label = f"{prefix}_{leg.index}_{time.time_ns()}"
            stop["evidence"] = await self.game.capture_evidence(label, fresh=False)
            self.position, self.heading = await vehicle_map_fix(self.game)
            self.game.patrol_map_relocalizations += 1
            stop["map_evidence"] = await self.game.capture_evidence(
                label + "_map", frame=self.game.last_parked_world_map[2]
            )
            stop["map_pose"] = {"position": self.position, "heading": self.heading}
            if leg.points[index] == CAMP_NORTHEAST_BRIDGE_STOP:
                along, _, aligned = northeast_bridge_guidance(self.position, self.heading)
                if not aligned or not -0.003 <= along <= 0.026:
                    await fail_parked_leg(
                        self,
                        leg,
                        index,
                        "东北斜桥入口停车复核未对正桥面",
                        code="overworld_v2_bridge_off_deck",
                    )
            if leg.points[index] == CAMP_NORTHEAST_BAY:
                error = distance(self.position, CAMP_NORTHEAST_BAY)
                if (
                    error > 0.019
                    or abs(self.position[1] - CAMP_NORTHEAST_BAY[1]) > 0.014
                    or abs(angle_diff_deg(CAMP_REVERSE_BAYS[CAMP_NORTHEAST_BAY], self.heading)) > 55.0
                ):
                    if allow_reverse_correction and error <= 0.100:
                        self.reset_clock()
                        return False
                    raise TaskError(
                        "overworld_v2_route_blocked",
                        "东北倒车复核仍在停车路段外",
                        details={
                            **stop,
                            "position": self.position,
                            "target": CAMP_NORTHEAST_BAY,
                            "leg_index": leg.index,
                            "waypoint_index": index,
                        },
                    )
            if leg.points[index] == CAMP_NORTHWEST_BAY:
                x, y = self.position
                tx, ty = CAMP_NORTHWEST_BAY
                if in_northwest_branch(self.position):
                    stop["nearby_stop"] = (
                        distance(self.position, CAMP_NORTHWEST_BAY) > NORTHWEST_STOP_RADIUS
                    )
                elif allow_reverse_correction and abs(x - tx) <= 0.020 and ty + 0.020 < y <= ty + 0.052:
                    self.game.ctx.log(f"西北支路还没进到停留区，从停车地图 {x:.3f},{y:.3f} 接着倒")
                    self.reset_clock()
                    return False
                else:
                    raise TaskError(
                        "overworld_v2_reverse_off_lane",
                        "西北倒车未到示范的支路停点",
                        details={
                            **stop,
                            "position": self.position,
                            "target": CAMP_NORTHWEST_BAY,
                            "leg_index": leg.index,
                            "waypoint_index": index,
                        },
                    )
            if leg.index == 11:
                deck = segment_progress(self.position, SOUTHEAST_BRIDGE_ENTRY, SOUTHEAST_BRIDGE_EXIT)
                if not 0.0 < deck["t_raw"] < 1.0 or deck["deviation"] > 0.014:
                    raise TaskError(
                        "overworld_v2_bridge_off_deck",
                        "东南横桥停点的实测车位在桥面之外",
                        details={
                            **stop,
                            "position": self.position,
                            "leg_index": leg.index,
                            "waypoint_index": index,
                        },
                    )
        else:
            fix = vehicle_minimap_fix(parked, self.position, radius=0.06, allow_low_contrast=True)
            if fix is not None and distance(self.position, fix) <= 0.020:
                self.position = tuple(0.5 * (a + b) for a, b in zip(self.position, fix))
            elif self.travel > 0.46:
                self.position, self.heading = await vehicle_map_fix(self.game)
                self.game.patrol_map_relocalizations += 1
        site = "西北支路边就近停留" if stop.get("nearby_stop") else "示范停点"
        self.game.ctx.log(f"{site} {leg.index}.{index}，停稳等 {WAIT_SECONDS:.0f} 秒")
        await asyncio.sleep(max(0.0, WAIT_SECONDS - (time.monotonic() - started)))
        self.game.camp_waits.append(
            {**stop, "position": self.position, "stationary_seconds": round(time.monotonic() - started, 2)}
        )
        self.reset_clock()

    async def keys(self, aim, desired, *, reverse=False):
        error = angle_diff_deg(aim, self.heading + min(14.0, max(-14.0, 0.19 * self.yaw_rate)))
        ctl = self.game.input
        keys = set()
        gas = "s" if reverse else "w"
        if abs(error) > 4.0:
            keys.add("d" if (error > 0) != reverse else "a")
        if self.speed < desired or (gas in ctl.held and self.speed < desired + 2.0):
            keys.add(gas)
        elif self.speed > desired + 7.0:
            keys.add("Space")
        changes = keys.symmetric_difference(ctl.held)
        for key in sorted(ctl.held - keys):
            await ctl.key_up(key)
        for key in sorted(keys - ctl.held):
            await ctl.key_down(key)
        return len(changes)


async def back_to_clearance(car, nose_heading, axis, *, stop_at=None, seconds=None):
    # Short taps moved only .002 on the stopped world map. Free the front
    # wheels by backing far enough to steer from the open dirt road again.
    start = car.position[axis]
    clear_at = start - 0.025 if stop_at is None else stop_at
    direction = 1.0 if clear_at > start else -1.0
    deadline = time.monotonic() + (
        seconds if seconds is not None else min(8.0, 1.5 + abs(clear_at - start) * 80.0)
    )
    try:
        while time.monotonic() < deadline and direction * (clear_at - car.position[axis]) > 0:
            await car.keys(nose_heading, 16.0, reverse=True)
            await asyncio.sleep(0.13)
            await car.measure(reverse=True)
    finally:
        await car.game.input.release()
    await car.relocalize()


async def back_to_east_apron(car, used, limit):
    """Re-enter from the east bank only after a stopped map confirms usable road."""
    while used < limit:
        used += 1
        # Leave turning room on the east bank. A later attempt may start there
        # but still need a little more room to correct its lateral position.
        east = max(SOUTHEAST_BRIDGE_APPROACH[0] + 0.010, car.position[0] + 0.012)
        east = min(east, EAST_BANK_BRIDGE_TURN[0] - 0.010)
        deadline = time.monotonic() + min(8.0, 2.0 + 0.9 * used + max(0.0, east - car.position[0]) * 95.0)
        car.game.ctx.log(f"东南桥口调位 {used}/{limit}，沿桥向倒回东岸，停车核对上桥位置")
        try:
            while car.position[0] < east and time.monotonic() < deadline:
                await car.keys(southeast_bridge_course(car.position, reverse=True), 10.0, reverse=True)
                await asyncio.sleep(0.13)
                await car.measure(reverse=True)
        finally:
            await car.game.input.release()
        await car.relocalize()
        along, lateral, yaw, _ = _bridge_line(
            car.position, car.heading, SOUTHEAST_BRIDGE_ENTRY, SOUTHEAST_BRIDGE_EXIT
        )
        if along <= -0.016 and abs(lateral) <= 0.014 and abs(yaw) <= 35.0:
            car.game.ctx.log("停车地图已确认回到东岸，有足够距离对正桥面")
            return used
    label = f"camp_bridge_entry_blocked_{time.time_ns()}"
    parked_map = car.game.last_parked_world_map[2]
    scene = await car.game.capture_evidence(label, fresh=True, required=True)
    map_scene = await car.game.capture_evidence(label + "_map", frame=parked_map, required=True)
    raise TaskError(
        "overworld_v2_route_blocked",
        "东南横桥东端受阻，停车地图未确认倒回东岸",
        details={
            "position": car.position,
            "map_pose": {"position": car.position, "heading": car.heading},
            "evidence": scene,
            "map_evidence": map_scene,
        },
    )


async def reverse_past_obstacle(car, target, used, limit, strikes, *, south_rock=False):
    """Measure reverse travel on the stopped map before putting power forward again."""
    origin = car.position
    nose = car.heading
    angle = math.radians(nose)
    forward = (math.sin(angle), -math.cos(angle))
    axis = 0 if abs(forward[0]) >= abs(forward[1]) else 1
    while True:
        level = min(strikes - 1 + int(south_rock), len(CAMP_REVERSE_LIMITS) - 1)
        seconds, clearance = CAMP_REVERSE_LIMITS[level]
        if level == 0:
            turn = angle_diff_deg(bearing_deg(origin, target), nose)
            await recover_from_stuck(
                car.game, used, turn_error=turn, reverse_sec=seconds, steer_while_reversing=True
            )
            await car.relocalize()
        else:
            car.game.ctx.log(f"同处受阻，沿车身直退最多 {seconds:.1f} 秒，退够车距即停车")
            stop_at = origin[axis] - forward[axis] * clearance
            await back_to_clearance(car, nose, axis, stop_at=stop_at, seconds=seconds)
        backed = sum(
            (start - end) * direction for start, end, direction in zip(origin, car.position, forward)
        )
        # Allow for the small shift between the rolling minimap and stopped map.
        if backed >= clearance - 0.003 or used >= limit:
            car.game.ctx.log(f"停车地图确认实退 {backed:.3f}，本次目标 {clearance:.3f}")
            return used, strikes
        used += 1
        strikes += 1


async def back_onto_north_road(car, points, first, last, used, retries):
    """Back off the inside shoulder and confirm clearance on the stopped map."""
    road = points[first - 1 : last + 1]
    start = car.position
    location = path_progress(start, road)
    for attempt in range(used + 1, retries + 1):
        here = car.position
        a, b = road[location["segment_index"] : location["segment_index"] + 2]
        offset = location["deviation"]
        if offset > NORTH_RETURN_LANE_RADIUS:
            lane = segment_progress(here, a, b)["closest"]
            nose = (bearing_deg(here, lane) + 180.0) % 360.0
        else:
            nose = bearing_deg(a, b)
        # Pull the wheels free before steering when the rear already points
        # towards the road. Further attempts use the freshly measured approach.
        if attempt == 1 and abs(angle_diff_deg(nose, car.heading)) < 50.0:
            nose = car.heading
        rear = math.radians(nose + 180.0)
        retreat = min(0.045, max(0.025, offset - 0.012))
        step = (retreat * math.sin(rear), -retreat * math.cos(rear))
        axis = 0 if abs(step[0]) > abs(step[1]) else 1
        seconds = NORTH_RETURN_REVERSE_SECONDS[min(attempt, len(NORTH_RETURN_REVERSE_SECONDS)) - 1]
        car.game.ctx.log(f"北路脱困 {attempt}/{retries}，低速倒车最多 {seconds:.1f} 秒")
        await back_to_clearance(car, nose, axis, stop_at=here[axis] + step[axis], seconds=seconds)

        location = path_progress(car.position, road)
        moved = distance(here, car.position)
        car.game.ctx.log(
            f"北路脱困 {attempt}/{retries}，停车实测位移 {moved:.3f}，离路心 {location['deviation']:.3f}"
        )
        if location["deviation"] <= NORTH_RETURN_LANE_RADIUS and distance(start, car.position) >= 0.015:
            return first + location["segment_index"], attempt
    return None, retries


async def pull_forward_from_reverse(car, aim, *, travel, seconds):
    start = car.position
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline and distance(car.position, start) < travel:
            await car.keys(aim, 13.0)
            await asyncio.sleep(0.13)
            await car.measure()
    finally:
        await car.game.input.release()
    await car.relocalize()


async def return_to_northeast_runup(car):
    # Once east of the bay, another eastbound reverse only increases the error.
    # Use forward gear on the dirt until there is room to reverse from its west end.
    deadline = time.monotonic() + min(13.0, 3.0 + 95.0 * distance(car.position, NORTHEAST_REVERSE_RUNUP))
    try:
        while car.position[0] > NORTHEAST_REVERSE_RUNUP[0] + 0.003 and time.monotonic() < deadline:
            west = angle_diff_deg(bearing_deg(car.position, NORTHEAST_REVERSE_RUNUP), 270.0)
            aim = 270.0 + max(-36.0, min(36.0, west))
            await car.keys(aim, 11.0)
            await asyncio.sleep(0.13)
            await car.measure()
    finally:
        await car.game.input.release()
    await car.relocalize()


async def drive_leg(car, leg, following, first, final, retries):
    game = car.game
    samples = Counter()
    events = []
    points = leg.points + following
    index = first
    resume_floor = first
    changes = recoveries = 0
    last_generic_block = None
    same_spot_strikes = 0
    turn_checked = ramp_runup_used = False
    cleared_ramp_barrel = False
    cleared_south_entry_rock = False
    reverse_corrected = False
    backed_off_red_wall = False
    backed_off_northwest_sign = False
    northwest_sign_attempts = 0
    reverse_recoveries = 0
    northwest_straight_heading = None
    parking_checks = 0
    backed_off_southwest_barracks = False
    bypassed_north_rock = False
    south_ramp = CAMP_SOUTH_RAMP_CREST in leg.points
    north_return = leg.index == 5 and leg.terrain == "road"
    north_checked = False
    bridge_checked = False
    last_northeast_bridge_fix = None
    active_since = last_progress = last_log = time.monotonic()
    progress_at = car.position
    while index < len(leg.points):
        car.waypoint = (leg, index)
        target = points[index]
        reverse_heading = CAMP_REVERSE_BAYS.get(target)
        backing = reverse_heading is not None
        pivot = index + 1 < len(leg.points) and points[index + 1] in CAMP_REVERSE_BAYS
        await asyncio.sleep(0.13)
        band = await car.measure(reverse=backing)
        if band is None:
            continue
        now = time.monotonic()
        point = car.position
        next_point = points[index + 1] if index + 1 < len(points) else None
        ramp_turn = target == CAMP_RAMP_TURN
        east_apron = leg.index == 10 and target == SOUTHEAST_BRIDGE_APPROACH
        bridge_entry = target == SOUTHEAST_BRIDGE_ENTRY
        southeast_deck = leg.index == 11 and index <= 3
        northeast_deck = leg.index == 9 and target in NORTHEAST_BRIDGE_DECK
        exit_point = None if pivot or backing or ramp_turn or southeast_deck else next_point
        terminal = final and index == len(leg.points) - 1
        central_parking = terminal and leg.index == 17
        wait = (
            target in (CAMP_RAMP_CREST, CAMP_SOUTH_RAMP_CREST)
            or (leg.index, index) in WAIT_POINTS
            or backing
        )
        narrow = leg.terrain == "courtyard" or target in BRIDGE_POINTS
        east_turn = leg.index == 10 and index >= 5
        northeast_entry = (leg.index == 8 and index >= 4) or (leg.index == 9 and index <= 2)
        northeast_apron = leg.index == 9 and index == 1
        south_entry = leg.index == 12 and index >= 6
        ramp = leg.index == 17 and not south_ramp and target[0] <= CAMP_RAMP_CREST[0]
        south_bend = south_ramp and target in CAMP_SOUTH_RAMP_BEND
        south_climb = south_ramp and target in CAMP_SOUTH_RAMP_STRAIGHT
        rock_turn = south_ramp and target in (CAMP_SOUTH_ROCK_OUTSIDE, CAMP_SOUTH_ROCK_EXIT)
        stone_corner = leg.index == 14 and index >= 3
        stone_exit = leg.index == 15 and index <= 5
        northwest_turn = leg.index == 15 and target[0] <= CAMP_NORTHWEST_APPROACH[0]
        red_wall_turn = leg.index == 13 and 3 <= index <= 7
        west_fence = leg.index == 16
        southwest_rock = leg.index == 2 and index <= 3
        southwest_exit = leg.index == 2 and index >= len(leg.points) - 2
        southwest_barracks = leg.index == 2 and 4 <= index < len(leg.points) - 1
        southwest_fork = leg.index == 1 and index >= len(leg.points) - 2
        north_bend = north_return and index >= 4
        ridge_bend = leg.index == 6 and target[1] <= 0.345
        radius = 0.016 if narrow or wait else 0.021
        if terminal or southwest_exit:
            radius = 0.012
        if (
            east_turn
            or bridge_entry
            or northeast_entry
            or ramp
            or south_bend
            or south_climb
            or stone_corner
            or stone_exit
            or red_wall_turn
            or west_fence
            or ridge_bend
            or pivot
            or backing
        ):
            radius = 0.008
        if northwest_turn:
            radius = 0.006
        northwest_stop = target == CAMP_NORTHWEST_BAY
        if northwest_stop and reverse_corrected:
            # Leave a little room for braking. The stopped world map still
            # decides whether the original demonstration point was reached.
            radius = NORTHWEST_STOP_RADIUS - 0.002
        if southwest_rock or southwest_barracks:
            radius = 0.007
        if north_bend:
            radius = 0.012
        if southeast_deck:
            radius = 0.007
        if rock_turn:
            radius = 0.006
        if south_entry and index >= 7:
            radius = 0.007
        if central_parking:
            radius = 0.008
        stopping = wait or pivot or terminal or northeast_apron or ramp_turn
        if north_return and index >= 6 and not north_checked:
            # The north loop has few landmarks at speed. Check a stopped map
            # before the inside bend where the old estimate drifted onto rocks.
            await car.relocalize()
            north_checked = True
            progress = path_progress(car.position, leg.points[resume_floor - 1 : index + 1])
            if progress["deviation"] <= NORTH_RETURN_LANE_RADIUS:
                index = resume_floor + progress["segment_index"]
            game.ctx.log(f"北路折返前已核对车位，接回第 {leg.index} 段折点 {index}")
            progress_at = car.position
            active_since = last_progress = time.monotonic()
            continue
        if (
            target in (EAST_BANK_BRIDGE_TURN, CAMP_NORTHWEST_APPROACH)
            and not turn_checked
            and distance(point, target) <= 0.030
        ):
            await car.relocalize()
            turn_checked = True
            progress_at = car.position
            active_since = last_progress = time.monotonic()
            continue
        if bridge_entry and not bridge_checked:
            await car.relocalize()
            if unsafe_bridge_entry(car.position, car.heading):
                recoveries = await back_to_east_apron(car, recoveries, retries)
            game.ctx.log("东南横桥已停车核对，沿桥面方向低速入桥")
            bridge_checked = True
            progress_at = car.position
            active_since = last_progress = time.monotonic()
            continue
        # At the rubble turn the demo selected reverse as soon as the nose pointed
        # west. A stopped car should back into the clear eastern lane from here.
        ready_to_back = (
            pivot
            and leg.index == 14
            and distance(point, target) < 0.028
            and abs(angle_diff_deg(281.0, car.heading)) < 39.0
        )
        if target == CAMP_NORTHWEST_PIVOT:
            # At the crates the first pass already faced southwest. Chasing
            # the exact pivot at steering lock made two circles in round 23.
            ready_to_back = (
                point[0] <= target[0] + 0.006
                and distance(point, target) <= 0.019
                and abs(angle_diff_deg(222.0, car.heading)) <= 22.0
            )
        crossed_reverse_stop = northwest_stop and (
            point[1] <= target[1] - 0.002
            or (on_northwest_east_shoulder(point) and point[1] <= target[1] + 0.015)
            or (
                in_northwest_branch(point)
                and (point[1] <= target[1] + 0.008 or car.speed < 1.0 or now - last_progress > 3.8)
            )
        )
        east_stop = target == CAMP_NORTHEAST_BAY
        east_beyond_lane = east_stop and northeast_reverse_needs_runup(point, car.heading)
        reached = passed_bend(point, points[index - 1], target, exit_point, radius)
        if northeast_deck:
            along, bridge_course, aligned = northeast_bridge_guidance(point, car.heading)
            leaving = target == NORTHEAST_BRIDGE_EXIT
            stalled = now - last_progress > 3.8 and distance(progress_at, point) < 0.009
            # A collision at 9.5 spun the car across the bridge. Generic steered
            # reverses then drove it under the deck. Check the stopped map first.
            if (
                not aligned
                or along < -0.003
                or stalled
                or now - active_since > 14.0
                or (leaving and along >= NORTHEAST_BRIDGE_LENGTH)
            ):
                await car.relocalize()
                point = car.position
                along, bridge_course, aligned = northeast_bridge_guidance(point, car.heading)
                if not aligned or along < -0.003:
                    await fail_parked_leg(
                        car,
                        leg,
                        index,
                        "东北斜桥停车复核发现车位或车头已偏离桥道",
                        code="overworld_v2_bridge_off_deck",
                    )
                no_advance = (
                    last_northeast_bridge_fix is not None and along <= last_northeast_bridge_fix + 0.002
                )
                if (
                    no_advance or (stalled and distance(progress_at, point) < 0.009)
                ) and along < NORTHEAST_BRIDGE_LENGTH:
                    await fail_parked_leg(
                        car,
                        leg,
                        index,
                        "东北斜桥行驶受阻，停车复核未见继续向东岸推进",
                        code="overworld_v2_bridge_off_deck",
                    )
                last_northeast_bridge_fix = along
                reached = passed_bend(point, points[index - 1], target, None, radius)
                progress_at = point
                now = active_since = last_progress = time.monotonic()
            if leaving:
                reached = along >= NORTHEAST_BRIDGE_LENGTH
        if central_parking:
            reached = distance(point, target) <= radius
        on_east_deck = bridge_entry and beyond_bridge_entrance(point, leg.points[2])
        if bridge_entry:
            reached = (reached or on_east_deck) and abs(
                angle_diff_deg(SOUTHEAST_BRIDGE_AXIS, car.heading)
            ) <= 18.0
        if ready_to_back or crossed_reverse_stop or east_beyond_lane or reached:
            if target in CAMP_BRIDGE_MARKERS:
                events.append({"name": CAMP_BRIDGE_MARKERS[target], "point": point, "time": time.time()})
            if pivot:
                if leg.index == 14 or target == CAMP_NORTHWEST_PIVOT:
                    await car.relocalize()
                    if (
                        target == CAMP_NORTHWEST_PIVOT
                        and 240.0 <= car.heading <= 315.0
                        and car.position[0] < 0.428
                    ):
                        northwest_straight_heading = car.heading
                else:
                    await game.input.release()
                    await _brake_to_rest(game, "Space")
                    car.reset_clock()
                suffix = "，先沿来路直退给路牌留出车宽" if northwest_straight_heading is not None else ""
                game.ctx.log(f"营内 {leg.index} 段在路口换倒挡，车头 {car.heading:.0f}°{suffix}")
            elif ramp_turn:
                # The outgoing turn goes around the concrete end post. Take the
                # leg-end photo with the wheels stopped; at 19 km/h the moving
                # handoff travelled .024 south while the snapshot was saved.
                if not turn_checked:
                    await car.relocalize()
                    turn_checked = True
                    if distance(car.position, target) > 0.012:
                        progress_at = car.position
                        active_since = last_progress = time.monotonic()
                        continue
                else:
                    await game.input.release()
                    await _brake_to_rest(game, "Space")
                    car.reset_clock()
            elif northeast_apron:
                await car.relocalize()
            elif wait:
                may_correct = reverse_recoveries < retries if east_stop else not reverse_corrected
                try:
                    parked = await car.wait_at_stop(leg, index, allow_reverse_correction=may_correct)
                except TaskError as error:
                    if not (
                        southeast_deck
                        and index == 2
                        and error.code == "overworld_v2_bridge_off_deck"
                        and recoveries < retries
                    ):
                        raise
                    # The stationary world map from wait_at_stop is authoritative.
                    # Retain the off-deck photo and earn the stop on a fresh crossing.
                    game.ctx.log(
                        f"桥面停车地图实测 {car.position[0]:.3f},{car.position[1]:.3f} 在桥外，回东岸重过"
                    )
                    car.reset_clock()
                    parked = False
                if parked is False:
                    if southeast_deck:
                        recoveries = await back_to_east_apron(car, recoveries, retries)
                        events.clear()
                        index = resume_floor = 1
                    elif east_stop and northeast_reverse_needs_runup(car.position, car.heading):
                        recoveries += 1
                        reverse_recoveries += 1
                        game.ctx.log(f"东北倒车偏离停点，挂前进挡回土路再倒 {reverse_recoveries}/{retries}")
                        await return_to_northeast_runup(car)
                    else:
                        reverse_corrected = True
                    progress_at = car.position
                    active_since = last_progress = time.monotonic()
                    continue
            elif central_parking:
                await car.relocalize()
                parking_checks += 1
                error = distance(car.position, target)
                if error > 0.018:
                    if parking_checks > min(2, retries) or error > 0.045:
                        label = f"camp_final_parking_{time.time_ns()}"
                        scene = await game.capture_evidence(label, fresh=True, required=True)
                        map_scene = await game.capture_evidence(
                            label + "_map", frame=game.last_parked_world_map[2], required=True
                        )
                        raise TaskError(
                            "overworld_v2_patrol_end_unconfirmed",
                            "零速大地图未确认中央停车位",
                            details={
                                "position": car.position,
                                "target": target,
                                "evidence": scene,
                                "map_evidence": map_scene,
                                "map_pose": {"position": car.position, "heading": car.heading},
                            },
                        )
                    game.ctx.log(f"中央停车位尚差 {error:.3f}，按零速大地图车位重新靠近")
                    progress_at = car.position
                    active_since = last_progress = time.monotonic()
                    continue
            elif east_apron:
                # The leg-end photo and journal write can take a second. Brake
                # before the handoff so a diagonal approach cannot coast off the lip.
                await game.input.release()
                await _brake_to_rest(game, "Space")
            if stopping or target in CAMP_BRIDGE_MARKERS:
                resume_floor = index + 1
            index += 1
            active_since = last_progress = time.monotonic()
            progress_at = point
            continue
        if distance(progress_at, point) >= 0.009:
            progress_at, last_progress = point, now
        deviation = segment_progress(point, points[index - 1], target)["deviation"]
        blocked = now - last_progress > 3.8
        if not northeast_deck and (blocked or deviation > 0.075 or now - active_since > 14.0):
            await car.relocalize()
            point = car.position
            at_waypoint = passed_bend(point, points[index - 1], target, exit_point, radius)
            if central_parking:
                if distance(point, target) <= 0.018:
                    parking_checks += 1
                    break
                at_waypoint = False
            if bridge_entry:
                at_waypoint = (at_waypoint or beyond_bridge_entrance(point, leg.points[2])) and abs(
                    angle_diff_deg(SOUTHEAST_BRIDGE_AXIS, car.heading)
                ) <= 18.0
            if at_waypoint:
                continue
            if southeast_deck and index <= 2 and (blocked or unsafe_bridge_entry(point, car.heading)):
                recoveries = await back_to_east_apron(car, recoveries, retries)
                # Returning to shore undoes this leg's entry. Count the actual
                # re-entry once and still require the original mid-deck stop.
                events.clear()
                index = resume_floor = 1
                progress_at = car.position
                active_since = last_progress = time.monotonic()
                continue
            outside = segment_progress(point, points[index - 1], target)["deviation"] > 0.075
            if backing and not blocked and not outside:
                progress_at = point
                active_since = last_progress = time.monotonic()
                continue
            if (
                outside
                and leg.terrain == "road"
                and not backing
                and resume_floor < index
                and not (north_return and blocked)
            ):
                # The stopped map outranks accumulated motion. Only retrace the
                # current road, after its last confirmed stop or bridge marker.
                previous = path_progress(point, leg.points[resume_floor - 1 : index + 1])
                earlier = resume_floor + previous["segment_index"]
                if earlier < index and previous["deviation"] <= 0.055:
                    index, target, outside, blocked = earlier, points[earlier], False, False
                    game.ctx.log(f"营内实测车位接回第 {leg.index} 段折点 {index}")
            ramp_runup = (
                blocked
                and retries > 0
                and not ramp_runup_used
                and target == CAMP_RAMP_CREST
                and 0.448 <= point[0] <= 0.470
                and 0.560 <= point[1] <= 0.590
            )
            south_runup = (
                blocked
                and south_climb
                and retries > 0
                and not ramp_runup_used
                and 0.546 <= point[0] <= 0.557
                and 0.628 <= point[1] <= 0.657
                and abs(angle_diff_deg(0.0, car.heading)) <= 35.0
            )
            ramp_barrel = (
                ramp
                and blocked
                and index in (4, 5, 6)
                and 0.446 <= point[0] <= 0.465
                and 0.589 <= point[1] <= 0.607
                and 32.0 <= car.heading <= 105.0
            )
            west_rocks = ramp and blocked and 0.405 <= point[0] <= 0.448 and 0.546 <= point[1] <= 0.598
            red_wall_verge = (
                leg.index == 14
                and index in (4, 5)
                and blocked
                and 0.617 <= point[0] <= 0.637
                and 0.448 <= point[1] <= 0.482
                and abs(angle_diff_deg(0.0, car.heading)) <= 35.0
            )
            northwest_sign = (
                blocked
                and northwest_stop
                and 0.420 <= point[0] <= 0.444
                and 0.370 <= point[1] <= 0.394
                and (northwest_sign_attempts > 0 or 140.0 <= car.heading <= 220.0)
            )
            south_entry_rock = (
                south_entry
                and blocked
                and 0.435 <= point[0] <= 0.451
                and 0.763 <= point[1] <= 0.792
                and 285.0 <= car.heading <= 345.0
            )
            if south_entry_rock and not cleared_south_entry_rock and recoveries < retries and not outside:
                progress_before_rock = point
                cleared_south_entry_rock = True
                recoveries += 1
                game.ctx.log("中央南口内侧石头受阻，向东南倒回土路再转北")
                await back_to_clearance(car, 311.0, axis=0, stop_at=0.463)
                if car.position[0] < 0.454 and recoveries < retries:
                    # At (.448,.777), 344°, steering in reverse left the parked
                    # pose unchanged. Unwind the wheels and back along the lane.
                    recoveries += 1
                    game.ctx.log("中央南口未退到东侧土路，沿当前车身直倒，再用停车地图核对")
                    await back_to_clearance(car, car.heading, axis=1, stop_at=0.800, seconds=5.0)
                point = car.position
                game.ctx.log(f"中央南口倒车后实测 {point[0]:.3f},{point[1]:.3f}，车头 {car.heading:.0f}°")
                if point[0] >= 0.454 or (point[1] >= 0.795 and point[1] - progress_before_rock[1] >= 0.010):
                    index = 9
                    game.ctx.log("停车地图已确认退出乱石，接回 12.9，沿右侧路线向北")
                    progress_at = point
                    active_since = last_progress = time.monotonic()
                    continue
            if red_wall_verge and not backed_off_red_wall and recoveries < retries and not outside:
                # In round 24 a short reverse freed only .002 before the car
                # drove onto the same verge. Back southwest into the dirt lane.
                game.ctx.log("红砖房右侧路肩受阻，向左后方倒回土路，停车核对退距")
                backed_off_red_wall = True
                recoveries += 1
                await back_to_clearance(car, 14.0, axis=1, stop_at=0.497)
                point = car.position
                if point[1] >= 0.484:
                    index = 4
                    progress_at = point
                    active_since = last_progress = time.monotonic()
                    continue
            if north_return and blocked and not backing and recoveries < retries:
                road = leg.points[resume_floor - 1 : index + 1]
                if path_progress(point, road)["deviation"] <= 0.080:
                    rejoin, recoveries = await back_onto_north_road(
                        car, points, resume_floor, index, recoveries, retries
                    )
                    point = car.position
                    if rejoin is not None:
                        index = rejoin
                        game.ctx.log(f"北路脱困后按停车地图接回第 {leg.index} 段折点 {index}")
                        progress_at = point
                        active_since = last_progress = time.monotonic()
                        continue
            used = reverse_recoveries if backing else recoveries
            if (
                outside
                or red_wall_verge
                or south_entry_rock
                or (west_rocks and recoveries >= 1)
                or (ramp_barrel and cleared_ramp_barrel)
                or (used >= retries and not (ramp_runup or south_runup))
            ):
                reason = "连续行驶后仍未接回当前路段"
                if red_wall_verge:
                    reason = "第 14 段红砖房右侧路肩受阻，停车复核未能接回土路"
                elif south_entry_rock:
                    reason = "中央南入口乱石处倒车后仍未确认退回土路"
                elif north_return:
                    reason = "第 5 段北路折返受阻，停车复核未能接回土路"
                elif northwest_stop and northwest_sign_attempts:
                    reason = "西北支路倒车受阻，停车地图复核仍未到示范停点"
                await fail_parked_leg(car, leg, index, reason)
            recoveries += 1
            if backing:
                reverse_recoveries += 1
            if blocked and west_fence and 0.430 <= point[0] <= 0.452 and 0.431 <= point[1] <= 0.455:
                await back_to_clearance(car, 193.0, axis=1)
                index = 2
            elif blocked and west_fence and 0.412 <= point[0] <= 0.433 and 0.515 <= point[1] <= 0.553:
                await back_to_clearance(car, 153.0, axis=1)
                index = 7
            elif (
                blocked
                and southwest_barracks
                and not backed_off_southwest_barracks
                and 0.147 <= point[0] <= 0.164
                and 0.821 <= point[1] <= 0.839
                and 290.0 <= car.heading <= 345.0
            ):
                # The nose at (.155,.831) is on the grass inside the corner. A short
                # straight reverse moved only .002 before driving onto the same shoulder.
                backed_off_southwest_barracks = True
                game.ctx.log("西南营房内侧草肩受阻，直倒回南侧土路，再绕西侧弯")
                await back_to_clearance(car, car.heading, axis=1, stop_at=0.854)
                if car.position[1] >= 0.846:
                    index = 5
                else:
                    recoveries = retries
            elif northwest_sign:
                northwest_straight_heading = None
                while northwest_sign_attempts < retries:
                    northwest_sign_attempts += 1
                    log = f"西北路牌脱困 {northwest_sign_attempts}/{retries}"
                    if northwest_sign_attempts == 1:
                        game.ctx.log(f"{log}，向东南前移")
                        await pull_forward_from_reverse(car, 145.0, travel=0.026, seconds=4.0)
                    elif northwest_sign_attempts == 2:
                        game.ctx.log(f"{log}，换右舵沿路口前移，最多 6 秒")
                        await pull_forward_from_reverse(car, 205.0, travel=0.036, seconds=6.0)
                    elif northwest_sign_attempts == 3:
                        # At (.429,.387), 211°, immediately reversing drove back
                        # onto the same post. Keep the gained angle and pull free.
                        game.ctx.log(f"{log}，回正车轮沿当前车头驶离，最多 6 秒")
                        await pull_forward_from_reverse(car, car.heading, travel=0.035, seconds=6.0)
                    elif northwest_sign_attempts % 2 == 0:
                        game.ctx.log(f"{log}，向东侧空地持续倒车，最多 6 秒")
                        await back_to_clearance(car, 250.0, axis=0, stop_at=0.448, seconds=6.0)
                    else:
                        game.ctx.log(f"{log}，向南前移腾出倒车空间，最多 6 秒")
                        await pull_forward_from_reverse(car, 179.0, travel=0.036, seconds=6.0)
                    x, y = car.position
                    if y >= 0.396 or y <= 0.370 or x >= 0.444 or reverse_recoveries == retries:
                        break
                    recoveries += 1
                    reverse_recoveries += 1
            elif blocked and backing:
                # A stopped reverse at (.625,.468) used to spend every retry on
                # map reads alone. Pull clear of the rear obstacle before retrying.
                aim = car.heading
                if reverse_recoveries % 2 and target == CAMP_NORTHEAST_BAY:
                    aim = 310.0 if point[0] >= 0.614 and point[1] >= 0.455 else (car.heading + 29.0) % 360.0
                elif reverse_recoveries % 2 == 0 and target != CAMP_NORTHEAST_BAY:
                    aim = (car.heading + 25.0) % 360.0
                game.ctx.log(f"营内 {leg.index}.{index} 倒车受阻，前移腾位 {reverse_recoveries}/{retries}")
                await pull_forward_from_reverse(car, aim, travel=0.022, seconds=5.0)
            elif (
                blocked
                and northwest_turn
                and not backing
                and not backed_off_northwest_sign
                and 0.414 <= point[0] <= 0.438
                and 0.373 <= point[1] <= 0.391
                and 260.0 <= car.heading <= 326.0
            ):
                # At (.426,.382), steering at full lock moved less than .003 across three
                # reverses. Back straight until the front clears the sign, then re-enter on dirt.
                backed_off_northwest_sign = True
                game.ctx.log("西北路牌旁受阻，直倒回土路，停车核对退距")
                await back_to_clearance(car, car.heading, axis=0, stop_at=0.451)
                if car.position[0] >= point[0] + 0.012:
                    index = leg.points.index(CAMP_NORTHWEST_APPROACH)
                else:
                    recoveries = retries
            elif blocked and stone_exit and 0.590 <= point[0] <= 0.623 and 0.432 <= point[1] <= 0.460:
                # A steered 0.9 s reverse left the front-left wheel against the
                # post. Back straight into the bay before rejoining the wider arc.
                game.ctx.log("石堆旁先直倒回东侧土路，核对退距再转入外侧弧线")
                await back_to_clearance(car, car.heading, axis=0, stop_at=0.635)
                if car.position[0] >= 0.621:
                    index = 2 if car.position[0] >= 0.635 else 3
                else:
                    recoveries = retries
            elif (
                leg.index == 13
                and index <= 2
                and blocked
                and 0.466 <= point[0] <= 0.485
                and 0.729 <= point[1] <= 0.761
                and 20.0 <= car.heading <= 75.0
            ):
                # At (.473,.743) three short steered reverses left the same
                # wheel against the fence. Back straight to the painted lane.
                game.ctx.log("中央南入口右侧围栏受阻，沿车身直退回黄线路面")
                await back_to_clearance(car, car.heading, axis=0, stop_at=0.456)
                if car.position[0] <= 0.463:
                    index = 1 if car.position[1] > leg.points[1][1] else 2
                else:
                    recoveries = retries
            elif ramp_barrel:
                # The right barrel is outside the concrete. A 0.9 s tap moved
                # the parked map by only .002 before the front wheel touched it again.
                cleared_ramp_barrel = True
                game.ctx.log("缓坡右侧油桶受阻，倒回坡前草地，重新对准坡心")
                await back_to_clearance(car, 84.0, axis=0, stop_at=0.417)
                if car.position[0] <= 0.427:
                    index = 3
            elif (
                blocked
                and ramp
                and index <= 3
                and 0.405 <= point[0] <= 0.431
                and 0.544 <= point[1] <= 0.568
            ):
                await back_to_clearance(car, 135.0, axis=1)
                index = 1
            elif (
                blocked and ramp and index <= 4 and 0.409 <= point[0] <= 0.435 and 0.568 < point[1] <= 0.592
            ):
                # Front-left wheel against the loose rocks before the ramp.
                # Reverse southwest into the grass before aiming past their tip.
                await back_to_clearance(car, 59.0, axis=0)
                index = 2
            elif south_runup:
                ramp_runup_used = True
                game.ctx.log("南坡前轮偏在坡口右边，倒回土路留出对正距离")
                await back_to_clearance(car, car.heading, axis=1, stop_at=point[1] + 0.020, seconds=4.0)
                index = leg.points.index(CAMP_SOUTH_RAMP_STRAIGHT[0])
            elif ramp_runup:
                # A short reverse left the front wheels hanging over the lip.
                # Back straight down the ramp, then climb with a rolling start.
                ramp_runup_used = True
                await back_to_clearance(car, 79.0, axis=0)
                index = 4
            elif (
                blocked
                and leg.index == 4
                and index == 10
                and not bypassed_north_rock
                and 0.327 <= point[0] <= 0.349
                and 0.154 <= point[1] <= 0.174
                and abs(angle_diff_deg(20.0, car.heading)) <= 22.0
            ):
                # The recorded north-facing car was south of the eastbound road.
                # Approaching the waypoint immediately after reversing hit the same rock.
                bypassed_north_rock = True
                game.ctx.log("北侧外环石头前受阻，退够车距后向右低速绕回土路")
                await back_to_clearance(car, car.heading, axis=1, stop_at=point[1] + 0.033, seconds=4.0)
                if car.position[1] - point[1] >= 0.018:
                    aim = bearing_deg(car.position, (target[0] + 0.018, point[1]))
                    game.ctx.log(f"倒车净空已确认，前进绕石，车头 {car.heading:.0f}°，目标 {aim:.0f}°")
                    await pull_forward_from_reverse(car, aim, travel=0.045, seconds=5.0)
            elif blocked and not backing:
                at_south_rock = south_ramp and 0.442 <= point[0] <= 0.471 and 0.635 <= point[1] <= 0.650
                same_spot = last_generic_block is not None and distance(point, last_generic_block) <= 0.018
                same_spot_strikes = same_spot_strikes + 1 if same_spot else 1
                last_generic_block = point
                recoveries, same_spot_strikes = await reverse_past_obstacle(
                    car, target, recoveries, retries, same_spot_strikes, south_rock=at_south_rock
                )
                if at_south_rock and car.position[0] < 0.451:
                    outside_point = (
                        CAMP_SOUTH_ROCK_OUTSIDE if car.position[0] < 0.444 else CAMP_SOUTH_ROCK_EXIT
                    )
                    if outside_point in leg.points:
                        index = leg.points.index(outside_point)
            progress_at = car.position
            active_since = last_progress = time.monotonic()
            continue
        lead = (0.028 if narrow else 0.042) + min(0.016, car.speed * 0.0004)
        if northwest_turn:
            lead = 0.013
        elif south_entry and index >= 10:
            lead = 0.033
        elif south_entry:
            lead = 0.016
        elif stone_corner or stone_exit or red_wall_turn or pivot:
            lead = 0.017
        elif ramp and index in (3, 4):
            lead = 0.024
        elif south_bend or rock_turn:
            lead = 0.013
        elif ramp or south_climb:
            lead = 0.019
        elif southeast_deck:
            lead = 0.016
        elif east_turn or northeast_entry:
            lead = 0.029
        elif southwest_rock or southwest_barracks:
            lead = 0.014
        elif north_bend:
            lead = 0.021
        elif southwest_exit or southwest_fork or west_fence or ridge_bend:
            lead = 0.025
        ahead = points
        if stopping or rock_turn or target == CAMP_NORTHWEST_EXIT:
            ahead = points[: index + 1]
        elif leg.end in CAMP_REVERSE_BAYS:
            ahead = leg.points[:-1]
        aim = bearing_deg(point, driving_target(point, ahead, index, lead))
        # The approach is westbound. At 12.8 a car still facing 265° has
        # enough steering lock but too little road to carry speed to the west.
        # Aim at the north edge of the stop, then follow the painted lane.
        entering_south_turn = (
            leg.index == 12
            and 235.0 <= car.heading <= 335.0
            and ((index in (7, 8) and distance(point, leg.points[8]) < 0.022) or index == 9)
        )
        if entering_south_turn:
            if index <= 8:
                x, y = leg.points[8]
                aim = bearing_deg(point, (x + 0.002, y - 0.005))
            else:
                aim = bearing_deg(point, leg.points[10])
        correcting_south_lane = (
            south_entry and index in (9, 10, 11) and point[0] < 0.454 and point[1] > 0.765
        )
        if correcting_south_lane:
            # A long lookahead from the west verge aims almost parallel to the
            # rocks. Rejoin the dirt to the right before accelerating north.
            aim = bearing_deg(point, (0.459, point[1] - 0.012))
        if (rock_turn or (south_bend and target == CAMP_SOUTH_RAMP_BEND[0])) and (
            point[1] >= 0.652 or point[0] >= CAMP_SOUTH_ROCK_EXIT[0] + 0.002
        ):
            # After clearing the rock, recover toward the dirt lane while
            # travelling east. Chasing a marker behind us turns across the road.
            forward = (max(target[0], point[0] + 0.020), target[1])
            aim = max(58.0, min(140.0, bearing_deg(point, forward)))
        if south_climb and abs(point[0] - CAMP_SOUTH_RAMP_CREST[0]) <= 0.012:
            # Keep the nose on the lane centre as the front wheels crest. Aiming
            # at the nearly coincident waypoint swung the car across the incline.
            lane = bearing_deg(point, (CAMP_SOUTH_RAMP_CREST[0], point[1] - 0.027))
            limit = 30.0 if point[1] > CAMP_SOUTH_RAMP_STRAIGHT[0][1] else 14.0
            aim = max(-limit, min(limit, angle_diff_deg(lane, 0.0)))
        if south_bend and target in CAMP_SOUTH_RAMP_BEND[:2] and point[0] >= 0.467 and point[1] > 0.661:
            # Clear the brick corner on its north side before heading east.
            aim = bearing_deg(point, (min(0.482, point[0] + 0.008), CAMP_SOUTH_RAMP_BEND[0][1]))
        if southeast_deck and index <= 2:
            aim = southeast_bridge_course(point)
        if northeast_deck:
            aim = bridge_course
        east_reverse_verge = target == CAMP_NORTHEAST_BAY and point[0] < 0.640 and point[1] >= 0.445
        if backing:
            reverse_target = target
            max_turn = 24.0
            if northwest_stop:
                if point[0] >= 0.428 or point[1] < 0.390:
                    northwest_straight_heading = None
                if point[1] > 0.377:
                    reverse_target = NORTHWEST_REVERSE_ENTRY
                max_turn = 58.0
            elif east_stop:
                if east_reverse_verge and point[0] < 0.635:
                    reverse_target = NORTHEAST_REVERSE_ENTRY
                max_turn = 42.0
            offset = angle_diff_deg(bearing_deg(point, reverse_target) + 180.0, reverse_heading)
            aim = reverse_heading + max(-max_turn, min(max_turn, offset))
            if northwest_straight_heading is not None:
                aim = northwest_straight_heading
            if (
                target == CAMP_NORTHEAST_BAY
                and not east_reverse_verge
                and car.speed < 4.0
                and point[0] < 0.630
            ):
                aim = car.heading
        if ramp and index >= 5 and 0.568 <= point[1] <= 0.584:
            aim = max(70.0, min(93.0, aim))
        turn = abs(angle_diff_deg(aim, car.heading))
        desired = 27.0 if narrow else 37.0
        if east_apron:
            desired = 10.0
        elif east_turn:
            desired = 19.0 if index == 5 else 13.0
        elif southeast_deck:
            desired = (
                8.0
                if bridge_entry and abs(angle_diff_deg(SOUTHEAST_BRIDGE_AXIS, car.heading)) > 18.0
                else 12.0
            )
        elif northeast_deck:
            desired = 12.0
        elif northeast_entry:
            desired = 16.0
        elif red_wall_turn:
            desired = 19.0 if index <= 4 else 15.0
        elif target == CAMP_NORTHWEST_EXIT:
            desired = 15.0
        elif west_fence or ridge_bend:
            desired = 21.0
        elif south_entry:
            # The westbound dirt road folds north in less than one normal
            # waypoint radius. Entering at 38 km/h carried the left wheels onto the rock.
            desired = 23.0 if index == 6 else 16.0
            if entering_south_turn or correcting_south_lane:
                desired = 9.0
        elif ramp:
            desired = 28.0 if index >= 5 else 19.0
            if index in (3, 4):
                desired = 16.0
        elif rock_turn or (south_ramp and next_point == CAMP_SOUTH_ROCK_OUTSIDE):
            desired = 20.0
        elif south_bend:
            desired = 17.0
        elif south_climb:
            desired = 28.0 if target != CAMP_SOUTH_RAMP_STRAIGHT[0] or turn <= 15.0 else 16.0
        elif southwest_rock:
            # The three passes cleared this rock at 13–18 km/h. At 37 the
            # car ricocheted into the wall before it could finish the bend.
            desired = 24.0 if index == 1 else 18.0
        elif southwest_barracks:
            desired = 22.0 if index == 4 else 17.0
        elif southwest_fork:
            desired = 23.0
        elif north_bend:
            desired = 22.0
        if stone_corner:
            desired = min(desired, 15.0 if index >= 4 else 21.0)
        if stone_exit:
            desired = min(desired, 19.0)
        if northwest_turn:
            desired = min(desired, 15.0)
        if backing:
            desired = 15.0 if northwest_stop else 22.0
            if east_reverse_verge or (east_stop and point[0] >= 0.635):
                desired = 13.0
        if turn > 60.0:
            desired = min(desired, 16.0)
        elif turn > 28.0:
            desired = min(desired, 23.0)
        if leg.index == 4 and index in (9, 10) and turn > 28.0 and car.speed > 30.0:
            desired = min(desired, 14.0)
        if next_point is not None and distance(point, target) < 0.060:
            bend = abs(
                angle_diff_deg(bearing_deg(target, next_point), bearing_deg(points[index - 1], target))
            )
            if bend > 45.0:
                desired = min(desired, 20.0)
        if stopping and target not in (CAMP_RAMP_CREST, CAMP_SOUTH_RAMP_CREST):
            desired = min(desired, max(9.0, distance(point, target) * 480.0))
        if northwest_stop and reverse_corrected and distance(point, target) <= 0.022:
            desired = min(desired, 6.0)
        changes += await car.keys(aim, desired, reverse=backing)
        samples[band] += 1
        if now - last_log >= 1.4:
            trace = getattr(game, "camp_drive_trace", None)
            if trace is not None:
                trace.append(
                    {
                        "at": time.time(),
                        "leg": leg.index,
                        "waypoint": index,
                        "position": point,
                        "heading": car.heading,
                        "observed_heading": car.observed_heading,
                        "aim": aim,
                        "kmh": car.speed,
                        "target_kmh": desired,
                        "commanded_gear": "reverse" if backing else "forward",
                        "keys": sorted(game.input.held),
                        **({"ramp": "south"} if south_ramp else {}),
                    }
                )
            game.ctx.log(
                f"营内 {leg.index}.{index}，车位 {point[0]:.3f},{point[1]:.3f}，车头 {car.heading:.0f}°，"
                f"目标 {aim:.0f}°，仪表 {car.speed:.0f} km/h"
            )
            last_log = now
    return CruiseResult(
        leg_index=leg.index,
        from_name=leg.from_name,
        to_name=leg.to_name,
        terrain=leg.terrain,
        position=car.position,
        pulses=changes,
        stuck_recoveries=recoveries,
        completed=True,
        bridge_events=tuple(events),
        heading=car.heading,
        speed_samples=tuple(samples.items()),
        stopped_map_verified=parking_checks > 0,
    )


async def fail_parked_leg(car, leg, index, reason, *, code="overworld_v2_route_blocked"):
    # The caller has just braked and read a stationary world map.
    parked_map = car.game.last_parked_world_map[2]
    name = f"camp_circuit_blocked_{time.time_ns()}"
    scene = await car.game.capture_evidence(name, fresh=True, required=True)
    map_scene = await car.game.capture_evidence(name + "_map", frame=parked_map, required=True)
    raise TaskError(
        code,
        reason,
        details={
            "leg_index": leg.index,
            "leg_name": f"{leg.from_name}->{leg.to_name}",
            "waypoint_index": index,
            "position": car.position,
            "target": leg.points[index],
            "map_pose": {"position": car.position, "heading": car.heading},
            "evidence": scene,
            "map_evidence": map_scene,
        },
    )


async def drive_south_ramp_if_blocked(car, leg, error, retries):
    # drive_leg obtained a stopped world map before reporting a blocked road.
    # Only the last leg's failed west approach can enter the filmed southern lane.
    game = car.game
    fix = error.details.get("map_pose") or {}
    x, y = fix.get("position") or (0.0, 0.0)
    if not (
        error.code == "overworld_v2_route_blocked"
        and leg.index == 17
        and retries > 0
        and CAMP_RAMP_CREST in leg.points
        and 0 < error.details.get("waypoint_index", 0) <= leg.points.index(CAMP_RAMP_CREST)
        and 0.386 <= x <= 0.471
        and 0.545 <= y <= 0.607
        and not any(stop["leg"] == 17 for stop in game.camp_waits)
    ):
        raise error
    game.camp_ramp_detour = {"west_approach": error.details}
    game.ctx.log("西侧缓坡实测受阻，沿南侧土路绕至另一处水泥坡口")
    if x > 0.411:
        if not 38.0 <= car.heading <= 151.0:
            raise error
        await back_to_clearance(car, 68.0 if y >= 0.569 else 135.0, axis=0, stop_at=0.397)
    x, y = car.position
    if not (0.375 <= x <= 0.418 and 0.545 <= y <= 0.628):
        raise error
    game.camp_ramp_detour["departure"] = {"position": car.position, "heading": car.heading}
    # A retreat from the barrel can already end on the southern dirt road.
    # Driving north to the first grass waypoint sent the car back toward the fence.
    entry = 1 if y >= 0.610 else 0
    if x >= 0.404 and y >= 0.622:
        entry = 2
    detour = replace(leg, points=(car.position, *CAMP_SOUTH_RAMP[entry:], leg.end))
    game.camp_ramp_detour["final_waypoint"] = len(detour.points) - 1
    return await drive_leg(car, detour, (), 1, True, retries)


async def cruise_circuit(
    game, legs, *, start_position, initial_heading, first_waypoint=1, max_stuck_retries=5, on_leg_done=None
):
    source = VideoTileSource(game, capture_key="__nteCampDriving")
    source.set_extra_regions({"map": MINIMAP, "speed": METER}, include_combat=False)
    car = CampCar(game, source, start_position, initial_heading)
    game.camp_waits = []
    game.camp_ramp_detour = None
    results = []
    try:
        for i, leg in enumerate(legs):
            following = legs[i + 1].points[1:4] if i + 1 < len(legs) else ()
            try:
                result = await drive_leg(
                    car, leg, following, first_waypoint if i == 0 else 1, not following, max_stuck_retries
                )
            except TaskError as error:
                if leg.index != 17 or following or error.code != "overworld_v2_route_blocked":
                    raise
                result = await drive_south_ramp_if_blocked(car, leg, error, max_stuck_retries)
            results.append(result)
            if on_leg_done:
                # The east-bank replay held A+W for a full second while its photo
                # was being saved. Coast through a checkpoint with the wheels straight.
                ctl = game.input
                if ctl.held.intersection(("a", "d")) or (leg.index == 1 and "w" in ctl.held):
                    await ctl.release()
                await on_leg_done(result)
    except TaskError as error:
        if car.waypoint is not None:
            leg, index = car.waypoint
            details = error.details
            for field, value in (
                ("leg_index", leg.index),
                ("leg_name", f"{leg.from_name}->{leg.to_name}"),
                ("terrain", leg.terrain),
                ("waypoint_index", index),
                ("target", leg.points[index]),
            ):
                if details.get(field) is None:
                    details[field] = value
            if not details.get("map_pose"):
                # Keep the last driving estimate distinct from a stopped world-map fix.
                details["last_driving_pose"] = {"position": car.position, "heading": car.heading}
                if details.get("position") is None:
                    details["position"] = car.position
        raise
    finally:
        await game.input.release()
        await source.close()
        game.camp_peak_speed = car.peak
    return results
