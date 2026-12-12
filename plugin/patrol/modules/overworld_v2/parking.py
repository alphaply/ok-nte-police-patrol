import asyncio
import math
import time
from dataclasses import dataclass

from ..overworld.overworld_navigation import reference
from ..overworld.overworld_patrol import arrow
from .routes import GATE, angle_diff_deg, distance
from .vehicle_control import (
    _brake_to_rest,
    _checkpoint_motion,
    _driving_minimap,
    safe_abort,
    vehicle_map_fix,
)
from .vision import (
    SOUTH_GATE_LANDMARK,
    gate_minimap_translation,
    south_gate_landmark_position,
    south_gate_marker_below_arrow,
    stopped_police_meter,
)

# Inner red border registered to police_camp_road_map.png. Aim at the road
# in the southeast portion of the box when approaching from the gate.
PARKING_BOUNDS = (0.499, 0.530, 0.891, 0.931)
TARGET = (0.521, 0.927)
ENTRANCE_STOP = (0.518, 0.959)
ENTRANCE_STOP_RADIUS = 0.010
RUNUP = (TARGET[0], GATE[1] + 0.054)
GATE_INSIDE_DEPTH = 0.018
RUNUP_BOUNDS = (0.445, 0.597, GATE[1] + 0.015, GATE[1] + 0.16)
HEADING = 0.0
HEADING_TOLERANCE = 5.0
RUNUP_HEADING_TOLERANCE = 2.0
# The stationary minimap arrow can differ from the final world map by several degrees.
PARKING_ESTIMATE_HEADING_TOLERANCE = 8.0
LANE_TOLERANCE = 0.004


def on_entry_line(point, heading):
    if abs(angle_diff_deg(heading, HEADING)) > RUNUP_HEADING_TOLERANCE:
        return False
    # A small yaw error outside the gate can miss the final point over the full run.
    projected_x = point[0] + (point[1] - TARGET[1]) * math.tan(math.radians(heading))
    return abs(point[0] - TARGET[0]) <= LANE_TOLERANCE and abs(projected_x - TARGET[0]) <= LANE_TOLERANCE


def aligned_runup(point, heading):
    return abs(point[1] - RUNUP[1]) <= 0.009 and on_entry_line(point, heading)


def in_parking_area(point):
    left, right, top, bottom = PARKING_BOUNDS
    return left <= point[0] <= right and top <= point[1] <= bottom


def parked(point, heading):
    return in_parking_area(point) and abs(angle_diff_deg(heading, HEADING)) <= HEADING_TOLERANCE


@dataclass(frozen=True)
class ParkingTarget:
    point: tuple[float, float]
    heading: float
    radius: float
    angle_tolerance: float
    north_entrance: bool = False
    maneuver_bounds: tuple[float, float, float, float] | None = None

    def can_maneuver(self, point):
        if self.maneuver_bounds is None:
            return can_align_parking(point)
        left, right, top, bottom = self.maneuver_bounds
        return left <= point[0] <= right and top <= point[1] <= bottom

    def accepts(self, point, heading):
        return (
            self.can_maneuver(point)
            and distance(point, self.point) <= self.radius
            and abs(angle_diff_deg(heading, self.heading)) <= self.angle_tolerance
            and (not self.north_entrance or entrance_parked(point, heading))
        )


ENTRANCE_TARGET = ParkingTarget(ENTRANCE_STOP, HEADING, ENTRANCE_STOP_RADIUS, HEADING_TOLERANCE)
entrance_parked = ENTRANCE_TARGET.accepts
# Midpoint of the two stopped world-map readings from the player's demonstrations.
DOORSTEP = ParkingTarget((0.5237, 0.9942), 0.0, 0.010, 15.0, maneuver_bounds=(0.493, 0.549, 0.977, 1.095))


def _parking_estimate_ready(point, heading):
    return (
        in_parking_area(point)
        and abs(angle_diff_deg(heading, HEADING)) <= PARKING_ESTIMATE_HEADING_TOLERANCE
    )


def can_align_parking(point):
    return 0.435 <= point[0] <= 0.582 and 0.885 <= point[1] <= GATE[1] - GATE_INSIDE_DEPTH


def _runup_area(point):
    left, right, top, bottom = RUNUP_BOUNDS
    return left <= point[0] <= right and top <= point[1] <= bottom


def parking_move(
    point,
    heading,
    curvature,
    *,
    runup=False,
    correcting=False,
    entrance=False,
    parking_target=ENTRANCE_TARGET,
):
    """Compare short forward and reverse arcs, including a change of gear before arrival."""
    target = RUNUP if runup else TARGET
    inside = _runup_area if runup else can_align_parking
    arrived = aligned_runup if runup else (parked if correcting else _parking_estimate_ready)
    if entrance:
        target, arrived, inside = parking_target.point, parking_target.accepts, parking_target.can_maneuver
    if arrived(point, heading):
        return None
    straight = (
        abs(point[0] - target[0]) <= LANE_TOLERANCE and abs(angle_diff_deg(heading, HEADING)) <= 2.0
        if entrance
        else on_entry_line(point, heading)
    )
    if (
        straight
        and (not entrance or abs(angle_diff_deg(parking_target.heading, 0.0)) <= 2.0)
        and abs(point[1] - target[1]) > 0.002
    ):
        return max(-0.033, min(0.033, point[1] - target[1])), 0

    return steering_move(
        point, heading, curvature, target, parking_target.heading if entrance else HEADING, inside, arrived
    )


def steering_move(
    point,
    heading,
    curvature,
    target,
    target_heading,
    inside,
    arrived,
    *,
    steps=(0.002, -0.002, 0.004, -0.004, 0.009, -0.009, 0.018, -0.018, 0.033, -0.033),
    first_gear=None,
    check_midpoint=False,
):
    """Search forward/reverse steering arcs, returning just the next measured manoeuvre."""

    def cost(x, y, yaw):
        return distance((x, y), target) + abs(angle_diff_deg(yaw, target_heading)) * 0.00065

    frontier = [(0.0, 0.0, *point, heading, None)]
    best = (float("inf"), None)
    for _ in range(6):
        next_moves = {}
        arrivals = []
        for _, travelled, x, y, yaw, first in frontier:
            for step in steps:
                if first is None and first_gear is not None and step * first_gear < 0:
                    continue
                for turn in (-1, 0, 1):
                    delta = turn * curvature * step
                    mid = math.radians(yaw + delta / 2)
                    nx, ny = x + step * math.sin(mid), y - step * math.cos(mid)
                    if not inside((nx, ny)):
                        continue
                    if check_midpoint:
                        half = math.radians(yaw + delta / 4)
                        if not inside((x + 0.5 * step * math.sin(half), y - 0.5 * step * math.cos(half))):
                            continue
                    nyaw = (yaw + delta) % 360.0
                    path_cost = travelled + abs(step) * 0.09 + 0.0007
                    score = cost(nx, ny, nyaw) + path_cost
                    action = first or (step, turn)
                    if arrived((nx, ny), nyaw):
                        arrivals.append((score, action))
                    if score < best[0]:
                        best = score, action
                    cell = round(nx / 0.002), round(ny / 0.002), round(nyaw / 3.0)
                    if cell not in next_moves or next_moves[cell][0] > score:
                        next_moves[cell] = (score, path_cost, nx, ny, nyaw, action)
        if arrivals:
            return min(arrivals, key=lambda item: item[0])[1]
        frontier = sorted(next_moves.values(), key=lambda item: item[0])[:160]
    return frontier[0][-1] if frontier else best[1]


def _parking_minimap(pixels):
    bearing = arrow(pixels, (156, 138), refine_north=True)
    if bearing is None:
        return None
    gate_position = south_gate_landmark_position(pixels)
    landmark = None
    if gate_position is not None:
        landmark = SOUTH_GATE_LANDMARK, gate_position
    else:
        partial_gate = south_gate_marker_below_arrow(pixels)
        if partial_gate is not None:
            landmark = "gate_below_arrow", partial_gate
    return _driving_minimap(pixels), math.degrees(bearing), landmark


async def _parked_minimap(game, pixels=None):
    for attempt in range(4):
        if attempt or pixels is None:
            pixels = reference(await game.frame(fresh=True))
        if stopped_police_meter(pixels):
            result = _parking_minimap(pixels)
            if result is not None:
                return result
        await asyncio.sleep(0.12)
    return None


def _parking_heading(bearing, bias, *, correcting=False):
    if correcting:
        return (bearing + bias) % 360.0
    error = abs(angle_diff_deg(bearing, HEADING))
    # The gate-entry arrow offset was observed on a different orientation.
    # Smoothly hand over to the direct north-up reading around the target yaw.
    weight = min(1.0, max(0.0, (error - 12.0) / 12.0))
    return (bearing + bias * weight) % 360.0


def _full_gate_position(landmark, offset=(0.0, 0.0)):
    if landmark is not None and landmark[0] == SOUTH_GATE_LANDMARK and offset is not None:
        return tuple(value + delta for value, delta in zip(landmark[1], offset))
    return None


def _parking_pose_from_minimap(
    before,
    after,
    point,
    heading,
    bias,
    step,
    *,
    correcting=False,
    position_offset=(0.0, 0.0),
    inside=can_align_parking,
):
    """Measure short parked-to-parked motion against the last accepted frame."""
    if after is None:
        return None
    before_mini, _, old_landmark = before
    after_mini, bearing, new_landmark = after
    same_landmark = (
        old_landmark is not None and new_landmark is not None and old_landmark[0] == new_landmark[0]
    )
    mark_motion = None
    if same_landmark:
        mark_motion = tuple(a - b for a, b in zip(new_landmark[1], old_landmark[1]))
    estimate = _full_gate_position(new_landmark, position_offset)
    if estimate is not None:
        if distance(estimate, point) > 0.060:
            return None
        movement = mark_motion if mark_motion is not None else tuple(a - b for a, b in zip(estimate, point))
        if math.hypot(*movement) > 0.045:
            return None
    else:
        movement = _checkpoint_motion(before_mini, after_mini)
        if movement is None and mark_motion is None:
            # Dark pavement can have too few corners for optical flow. Only use
            # a small displacement that agrees in both directions at rest.
            forward = gate_minimap_translation(before_mini, after_mini)
            if forward is not None and math.hypot(*forward) <= 0.035:
                reverse = gate_minimap_translation(after_mini, before_mini)
                if reverse is not None and math.hypot(*(a + b for a, b in zip(forward, reverse))) <= 0.005:
                    movement = forward
        if mark_motion is not None:
            if movement is None and math.hypot(*mark_motion) <= 0.045:
                movement = mark_motion
            elif movement is not None and distance(movement, mark_motion) > 0.013:
                return None
        if movement is None:
            return None
        estimate = tuple(float(a + b) for a, b in zip(point, movement))
    yaw = _parking_heading(bearing, bias, correcting=correcting)
    delta = angle_diff_deg(yaw, heading)
    dx, dy = movement
    midpoint = math.radians(heading + delta / 2)
    along = dx * math.sin(midpoint) - dy * math.cos(midpoint)
    if abs(delta) > 80.0 or math.copysign(1.0, step) * along < -0.004:
        return None
    return (estimate, yaw) if inside(estimate) else None


def _calibrate_parked_minimap(point, heading, minimap):
    bias = angle_diff_deg(heading, minimap[1])
    mark = _full_gate_position(minimap[2])
    offset = tuple(a - b for a, b in zip(point, mark)) if mark is not None else None
    return bias, offset


async def align_parking(game, *, tracked_pose, entrance=False, parking_target=ENTRANCE_TARGET):
    """Continue the gate minimap track and open the map only for the final parked pose."""
    point, heading = tracked_pose
    trace = []
    ctl = game.input
    curvature = 900.0
    gain = {"w": 0.023, "s": 0.023}
    minimum_hold = {"w": 0.30, "s": 0.30}
    minimap = None
    bias = getattr(game, "gate_heading_bias", 0.0)
    position_offset = (0.0, 0.0)
    correction_anchor = tracked_pose if entrance else None
    correction_moves = 0
    start_estimate = None
    first_map_evidence = None
    map_evidence = None
    failure = "红框定点停车未通过，保留现场"
    best_stop_error = math.inf
    last_progress = time.monotonic()
    stationary_moves = 0
    stationary_anchor = tracked_pose
    best_map_error = math.inf
    stagnant_maps = 0
    target_point = parking_target.point if entrance else TARGET
    target_heading = parking_target.heading if entrance else HEADING
    inside = parking_target.can_maneuver if entrance else can_align_parking

    def pose_error(position, yaw):
        return distance(position, target_point) + abs(angle_diff_deg(target_heading, yaw)) * 0.00065

    def map_stalled(position, yaw):
        nonlocal stagnant_maps, best_map_error
        error = pose_error(position, yaw)
        if error < best_map_error - 0.001:
            best_map_error, stagnant_maps = error, 0
        else:
            stagnant_maps += 1
        return stagnant_maps >= 3

    if entrance:
        if parking_target.accepts(point, heading):
            return point, heading, trace
        if inside(point):
            minimap = await _parked_minimap(game)
        if minimap is None:
            await safe_abort(
                game,
                "overworld_v2_gate_stop_offset",
                "门内调位缺少可用车位或零速小地图",
                position=point,
                state={"heading": heading, "target": parking_target.point},
            )
        bias, position_offset = _calibrate_parked_minimap(point, heading, minimap)
    while True:
        correcting = correction_anchor is not None
        ready = parking_target.accepts if entrance else parked if correcting else _parking_estimate_ready
        if ready(point, heading):
            minimap = await _parked_minimap(game)
            if minimap is None:
                failure = "最终开图前未确认车辆零速和车头，已保留停车现场"
                break
            heading = _parking_heading(minimap[1], bias, correcting=correcting)
            measured = _full_gate_position(minimap[2], position_offset)
            if measured is not None:
                point = measured
        if ready(point, heading):
            if correction_anchor is not None:
                start_point, start_heading = correction_anchor
                changed = (
                    distance(start_point, point) >= 0.001
                    or abs(angle_diff_deg(heading, start_heading)) >= 1.0
                )
                if not correction_moves or not changed:
                    failure = "停车修正后未确认有效位移或转向，已保留停车现场"
                    break
            start_estimate = point, heading
            game.gate_map_phase = "alignment" if entrance else "final_verify" if correcting else "final"
            try:
                point, heading = await vehicle_map_fix(game)
            finally:
                game.gate_map_phase = "driving"
            if (parking_target.accepts if entrance else parked)(point, heading):
                return point, heading, trace
            parked_map = getattr(game, "last_parked_world_map", None)
            if parked_map is not None and parked_map[1] == point:
                map_evidence = await game.capture_evidence(
                    f"police_gate_parking_map_{time.time_ns()}", frame=parked_map[2], required=True
                )
            failure = "终点地图未确认红框车位和朝向，已停车保留现场"
            if not inside(point):
                break
            if map_stalled(point, heading):
                failure = "连续零速大地图确认停车修正未接近目标"
                break
            first_map_evidence = first_map_evidence or map_evidence
            correction_anchor = point, heading
            correction_moves = 0
            stationary_anchor, stationary_moves = correction_anchor, 0
            minimap = await _parked_minimap(game)
            if minimap is None:
                failure = "终点地图超限，关图后未确认车辆零速和车头，已保留停车现场"
                break
            bias, position_offset = _calibrate_parked_minimap(point, heading, minimap)
            game.ctx.log(
                f"终点地图校准车位 {point[0]:.4f},{point[1]:.4f}，车头 {heading:.1f}°，继续停车修正"
            )
            continue
        if not inside(point):
            break
        if minimap is None:
            minimap = await _parked_minimap(game)
            if minimap is None:
                failure = "车已停稳，小地图无法确认初始车头和车位"
                break
            heading = _parking_heading(minimap[1], bias, correcting=correcting)
            landmark = minimap[2]
            if landmark is not None and landmark[0] == SOUTH_GATE_LANDMARK:
                point = landmark[1]
                if not inside(point):
                    failure = "车已停稳，南门图标确认车位已离开停车区域"
                    break
            if ready(point, heading):
                continue
        move = parking_move(
            point,
            heading,
            curvature,
            correcting=correcting,
            entrance=entrance,
            parking_target=parking_target,
        )
        if move is None:
            break
        step, turn = move
        gear = "w" if step > 0 else "s"
        side = {-1: "a", 0: None, 1: "d"}[turn]
        seconds = min(1.8, max(minimum_hold[gear], (abs(step) / gain[gear]) ** 0.55))
        game.last_parked_world_map = None
        if side:
            await ctl.key_down(side)
        try:
            await ctl.hold(gear, seconds)
        finally:
            if side:
                await ctl.key_up(side)
        stopped = await _brake_to_rest(game, "Space")
        current = await _parked_minimap(game, stopped)
        fix = _parking_pose_from_minimap(
            minimap,
            current,
            point,
            heading,
            bias,
            step,
            correcting=correcting,
            position_offset=position_offset,
            inside=inside,
        )
        movement = dict(start=point, heading=heading, gear=gear, steer=side, seconds=round(seconds, 2))
        if correcting:
            correction_moves += 1
            movement["after_map_correction"] = True
        for _ in range(2):
            if fix is not None or current is None:
                break
            current = await _parked_minimap(game)
            fix = _parking_pose_from_minimap(
                minimap,
                current,
                point,
                heading,
                bias,
                step,
                correcting=correcting,
                position_offset=position_offset,
                inside=inside,
            )
        if fix is None or time.monotonic() - last_progress > 14.0:
            # The marker can be hidden under the arrow when reversing on this short road.
            game.gate_map_phase = "alignment" if entrance else "final_verify" if correcting else "final"
            try:
                point, heading = await vehicle_map_fix(game)
            finally:
                game.gate_map_phase = "driving"
            trace.append(
                {**movement, "end": point, "end_heading": heading, "position_source": "alignment_map"}
            )
            if (parking_target.accepts if entrance else parked)(point, heading):
                return point, heading, trace
            parked_map = getattr(game, "last_parked_world_map", None)
            if parked_map is not None and parked_map[1] == point:
                map_evidence = await game.capture_evidence(
                    f"police_gate_parking_map_{time.time_ns()}", frame=parked_map[2], required=True
                )
            if not inside(point) or map_stalled(point, heading):
                failure = "门内零速复核未确认可继续调位，保留大地图"
                break
            correction_anchor = point, heading
            correction_moves = 0
            stationary_anchor, stationary_moves = correction_anchor, 0
            minimap = await _parked_minimap(game)
            if minimap is None:
                failure = "门内停车地图校准后未确认小地图或零速"
                break
            bias, position_offset = _calibrate_parked_minimap(point, heading, minimap)
            best_stop_error, last_progress = math.inf, time.monotonic()
            continue
        after, yaw = fix
        minimap = current
        travel = distance(point, after)
        landmark = current[2]
        source = (
            "south_gate_landmark"
            if _full_gate_position(landmark, position_offset) is not None
            else "minimap"
        )
        trace.append({**movement, "end": after, "end_heading": yaw, "position_source": source})
        game.ctx.log(
            f"定点停车 {len(trace)}：{gear.upper()}+{(side or '直行').upper()} {seconds:.2f} 秒，"
            f"车位 {after[0]:.4f},{after[1]:.4f}，车头 {yaw:.1f}°，离目标 {distance(after, target_point):.4f}"
        )
        gain[gear] = max(0.007, min(0.060, 0.5 * gain[gear] + 0.5 * travel / seconds**1.82))
        if travel < 0.001:
            minimum_hold[gear] = min(1.35, seconds + 0.20)
        else:
            minimum_hold[gear] = max(0.30, minimum_hold[gear] - 0.10)
        if side and travel > 0.004:
            observed = angle_diff_deg(yaw, heading) / (math.copysign(travel, step) * turn)
            if observed > 0:
                curvature = max(350.0, min(1800.0, 0.5 * curvature + 0.5 * observed))
        point, heading = after, yaw
        if (
            distance(point, stationary_anchor[0]) < 0.001
            and abs(angle_diff_deg(heading, stationary_anchor[1])) < 1.0
        ):
            stationary_moves += 1
        else:
            stationary_anchor, stationary_moves = (point, heading), 0
        if stationary_moves >= 4:
            failure = "连续调位后停车画面仍无位移和转向"
            break
        stop_error = pose_error(point, heading)
        if stop_error < best_stop_error - 0.001:
            best_stop_error, last_progress = stop_error, time.monotonic()
    await safe_abort(
        game,
        "overworld_v2_gate_parking_offset",
        failure,
        position=point,
        state={
            "heading": heading,
            "target": target_point,
            "target_heading": target_heading,
            "moves": trace,
            "estimated_parking_pose": start_estimate,
            "first_map_evidence": first_map_evidence,
            "map_evidence": map_evidence,
        },
    )
