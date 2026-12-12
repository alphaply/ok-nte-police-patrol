import asyncio
import math
import time

import cv2
import numpy as np

from ...combat.combat_capture import VideoTileSource
from ...errors import TaskError
from ..overworld.overworld_patrol import arrow
from .departure import westbound_pickup
from .parking import DOORSTEP, align_parking
from .routes import angle_diff_deg, bearing_deg, distance, segment_progress
from .south_gate import _parking_hud_after_map
from .speed_control import dashboard_kmh
from .vehicle_control import (
    _brake_to_rest,
    _roadside_pose,
    limit_gate_map_reads,
    patrol_start_taps,
    pulse_throttle,
    vehicle_map_fix,
)
from .vision import (
    SOUTH_GATE_LANDMARK,
    _vehicle_landmark_offset,
    cruiser_speed_band,
    moving_gate_position,
    police_driver_meter,
)

DOORSTEP_ROUTE = "south-gate-doorstep-west-8"
# The third drive turned from the yellow centre line here. Its approach leaves
# a lane of turning room before the right shoulder, even from an angled pickup.
ROAD_TURN = (0.150, 1.646)
# The successful approaches passed north of the first tree, then east of the
# second trunk at (.501, 1.087) before straightening on the gate's dirt road.
SLOPE = (
    (0.102, 1.466),
    (0.302, 1.217),
    (0.355, 1.191),
    (0.426, 1.143),
    (0.461, 1.123),
    (0.485, 1.106),
    (0.505, 1.092),
    (0.519, 1.080),
    (0.5237, 1.059),
    DOORSTEP.point,
)
MAP_UNITS_PER_KMH_SECOND = 0.00084
# The arrow covers the gate icon on the final straight. At a .013 margin the
# third drive's stopped world map still placed the car .0078 inside the target.
DOORSTEP_BRAKE_MARGIN = 0.019
MINIMAP = (68, 50, 176, 176)
METER = (830, 940, 214, 72)


def _road_heading(point):
    return max(241.0, min(279.0, bearing_deg(point, ROAD_TURN) % 360.0))


async def launch_toward_west(game, pose):
    point, heading = pose
    if not westbound_pickup(point, heading):
        raise TaskError(
            "overworld_v2_reference_spawn",
            "本轮警车不在西向路肩起点",
            details={"position": point, "heading": heading},
        )
    game.police_pickup_position = point
    game.police_first_gas_at = time.monotonic()
    aim = _road_heading(point)
    error = angle_diff_deg(aim, heading)
    steer = ("d" if error > 0 else "a") if abs(error) > 4.5 else None
    steer_seconds = min(0.67, abs(error) / 45.0) if steer else 0.0
    await pulse_throttle(game, 1.15, 0.0, steer_key=steer, steer_seconds=steer_seconds)
    game.ctx.log(f"沿公路向西起步，车头 {heading:.1f}°，驶向车道内侧 {aim:.1f}°")
    return {
        "point": point,
        "heading": heading,
        "target_heading": aim,
        "steer_key": steer,
        "steer_seconds": steer_seconds,
    }


def _slope_aim(point):
    # Look through the bend early enough to finish turning before the gate.
    projections = [segment_progress(point, a, b) for a, b in zip(SLOPE, SLOPE[1:])]
    index = min(range(len(projections)), key=lambda i: projections[i]["deviation"])
    start = projections[index]["closest"]
    lead = 0.075 if point[0] < 0.45 else 0.030
    for end in SLOPE[index + 1 :]:
        length = distance(start, end)
        if lead < length:
            return tuple(a + lead / length * (b - a) for a, b in zip(start, end))
        lead -= length
        start = end
    return DOORSTEP.point


def _position_fix(pixels, speed):
    paired = moving_gate_position(pixels)
    if paired is not None:
        return paired
    mini = cv2.cvtColor(pixels[50:226, 68:244], cv2.COLOR_BGR2GRAY)
    # The moving map zooms out. The manual run measured 177 px/unit at 72 km/h.
    scale = max(177.0, 230.0 - max(0.0, speed - 20.0) * 1.02)
    for name, center in ((SOUTH_GATE_LANDMARK, (0.5240, 1.0033)), ("road_race_flag.png", (0.273, 1.54))):
        offset = _vehicle_landmark_offset(mini, name)
        if offset is None and name == SOUTH_GATE_LANDMARK:
            offset = _vehicle_landmark_offset(mini, name, scale=1.1)
        if offset is not None:
            return center[0] - offset[0] / scale, center[1] - offset[1] / scale
    return None


def _course(stage, point, heading):
    if stage == "公路直行" and point[0] <= ROAD_TURN[0] + 0.005:
        stage = "帐篷西端右转"
    if stage == "帐篷西端右转" and abs(angle_diff_deg(0.0, heading)) < 14.0:
        stage = "帐篷西侧向北"
    if stage == "帐篷西侧向北" and point[1] <= SLOPE[0][1]:
        stage = "上坡"
    if stage == "公路直行":
        return stage, _road_heading(point), 40.0
    if stage == "帐篷西端右转":
        return stage, 0.0, 43.0
    if stage == "帐篷西侧向北":
        return stage, 0.0, 46.0
    if point[1] > 1.125:
        return stage, bearing_deg(point, _slope_aim(point)), 43.0 if point[0] >= 0.405 else 54.0
    ahead = point[1] - DOORSTEP.point[1]
    return "门前", bearing_deg(point, _slope_aim(point)), min(35.0, max(9.0, ahead * 300.0))


def _slope_obstacle(point):
    if 0.320 < point[0] < 0.385 and 1.145 < point[1] < 1.197:
        return "middle_tree"
    if 0.445 < point[0] < 0.53 and 1.08 < point[1] < 1.17:
        return "upper_bend"
    return None


async def _back_from_slope_tree(game):
    from .driving import recover_from_stuck

    await game.input.release()
    await _brake_to_rest(game, "Space")
    game.gate_map_phase = "recovery"
    try:
        before, heading = await vehicle_map_fix(game)
        obstacle = _slope_obstacle(before)
        if not obstacle:
            return None
        near_gate_tree = before[0] >= 0.489 and before[1] <= 1.104
        if obstacle == "middle_tree":
            game.ctx.log("地图已确认坡中斜树位置，倒出车头后从树的东南侧接回上坡路")
            await recover_from_stuck(game, 1, turn_error=angle_diff_deg(95.0, heading), reverse_sec=1.6)
        elif near_gate_tree:
            game.ctx.log("门外树旁已核对车位，先直退，倒挡后段把车头转向右侧土路")
            await recover_from_stuck(game, 1, turn_error=angle_diff_deg(80.0, heading), reverse_sec=2.0)
        else:
            game.ctx.log("上坡末弯停车地图已确认，短倒留出车头向北转弯的空间")
            await recover_from_stuck(
                game,
                1,
                turn_error=angle_diff_deg(0.0, heading),
                reverse_sec=1.2,
                steer_while_reversing=True,
            )
        point, new_heading = await vehicle_map_fix(game)
        game.gate_obstacle_recoveries.append(
            {
                "obstacle": obstacle,
                "before": before,
                "after": point,
                "heading_before": heading,
                "heading_after": new_heading,
            }
        )
        if distance(before, point) < 0.006:
            return None
        return point, new_heading
    finally:
        game.gate_map_phase = "driving"


async def _drive_slope(game, launch):
    ctl = game.input
    source = VideoTileSource(game, capture_key="__ntePoliceSlope")
    source.set_extra_regions({"map": MINIMAP, "speed": METER}, include_combat=False)
    pixels = np.zeros((1012, 1044, 3), dtype=np.uint8)
    point, heading = launch["point"], launch["heading"]
    speed = 10.0
    peak = 0
    stage = "公路直行"
    started = previous = last_yaw = last_speed = last_log = time.monotonic()
    last_moving = started
    last_driver = started
    recovered_obstacles = set()
    launch_retries = 0
    trace = game.gate_approach_fixes
    try:
        while time.monotonic() - started < 65.0:
            sample = await source.capture()
            now = time.monotonic()
            if sample is None:
                if now - previous > 2.0:
                    raise TaskError("no_video", "警车驾驶画面停止更新", details={"position": point})
                await asyncio.sleep(0.05)
                continue
            for name, (x, y, w, h) in (("map", MINIMAP), ("speed", METER)):
                pixels[y : y + h, x : x + w] = sample.tile(name)
            dt = min(now - previous, 1.0)
            previous = now
            measured_yaw = arrow(sample.tile("map"), (88, 88), refine_north=True)
            old_heading = heading
            if measured_yaw is not None:
                heading = math.degrees(measured_yaw) % 360.0
            band = cruiser_speed_band(pixels)
            kmh = dashboard_kmh(pixels, band)
            if kmh is not None:
                last_speed = now
                speed = kmh
                peak = max(peak, kmh)
            elif now - last_speed > 0.6:
                speed = {"zero": 0.0, "1-9": 6.0, "10-19": 15.0, "20+": max(25.0, speed)}.get(band, speed)
            if band != "unknown" or kmh is not None or police_driver_meter(pixels):
                last_driver = now
            if now - last_driver > 1.8:
                raise TaskError(
                    "overworld_v2_driver_hud_lost", "上坡途中驾驶仪表消失", details={"position": point}
                )
            yaw_change = angle_diff_deg(heading, old_heading)
            yaw = math.radians(old_heading + yaw_change * 0.5)
            step = speed * MAP_UNITS_PER_KMH_SECOND * dt
            point = point[0] + math.sin(yaw) * step, point[1] - math.cos(yaw) * step
            fix = _position_fix(pixels, speed)
            if fix is not None and distance(point, fix) <= 0.14:
                # Smooth single-pixel icon quantization across steering samples.
                point = tuple(a + 0.35 * (b - a) for a, b in zip(point, fix))
            stage, aim, desired_speed = _course(stage, point, heading)
            game.gate_drive_stage = stage
            if stage == "门前" and point[1] <= DOORSTEP.point[1] + DOORSTEP_BRAKE_MARGIN + max(
                0.003, speed * 0.00038
            ):
                break
            if speed > 5.0:
                last_moving = now
            if now - last_moving > 3.2 and "w" in ctl.held:
                if (
                    stage == "公路直行"
                    and distance(point, launch["point"]) < 0.045
                    and launch_retries < 2
                    and westbound_pickup(point, heading)
                ):
                    launch_retries += 1
                    await ctl.release()
                    await _brake_to_rest(game, "Space")
                    if launch_retries == 1:
                        game.ctx.log("公路起步零速，重新挂前进挡，短按油门起步")
                        await patrol_start_taps(ctl, count=5)
                    else:
                        game.ctx.log("公路起步仍受阻，倒出车距后向右错开前车")
                        await ctl.hold("s", 1.45)
                        parked = await _brake_to_rest(game, "Space")
                        pose = _roadside_pose(parked)
                        if pose and distance(point, pose[0]) < 0.09:
                            point, heading = pose
                        await pulse_throttle(game, 0.9, 0.0, steer_key="d", steer_seconds=0.45)
                    previous = last_moving = last_yaw = last_speed = time.monotonic()
                    continue
                obstacle = _slope_obstacle(point)
                if obstacle and obstacle not in recovered_obstacles:
                    recovered_obstacles.add(obstacle)
                    settled = await _back_from_slope_tree(game)
                    if settled is not None:
                        point, heading = settled
                        speed = 0.0
                        previous = last_moving = last_driver = last_yaw = last_speed = time.monotonic()
                        continue
                    if (
                        game.gate_obstacle_recoveries
                        and game.gate_obstacle_recoveries[-1]["obstacle"] == obstacle
                    ):
                        fix = game.gate_obstacle_recoveries[-1]
                        raise TaskError(
                            "overworld_v2_road_stalled",
                            "上坡树旁倒车后未取得足够间距",
                            details={
                                "position": fix["after"],
                                "map_pose": {"position": fix["after"], "heading": fix["heading_after"]},
                            },
                        )
                raise TaskError(
                    "overworld_v2_road_stalled", "持续给油仍停在原地", details={"position": point}
                )
            lead_yaw = 0.0
            if measured_yaw is not None:
                lead_yaw = max(-18.0, min(18.0, 0.22 * yaw_change / max(0.08, now - last_yaw)))
                last_yaw = now
            error = angle_diff_deg(aim, heading + lead_yaw)
            if abs(error) > 42.0 and stage != "帐篷西端右转":
                desired_speed = min(desired_speed, 29.0)
            steer = ("d" if error > 0 else "a") if abs(error) > 4.5 and now - last_yaw < 0.65 else None
            keys = set()
            if steer is not None:
                keys.add(steer)
            if speed < desired_speed or ("w" in ctl.held and speed < desired_speed + 3.0):
                keys.add("w")
            elif speed >= desired_speed + 13.0:
                keys.add("Space")
            for key in sorted(ctl.held - keys):
                await ctl.key_up(key)
            for key in sorted(keys - ctl.held):
                await ctl.key_down(key)
            if now - last_log >= 0.8:
                trace.append(
                    {
                        "point": point,
                        "heading": heading,
                        "speed_kmh": kmh,
                        "band": band,
                        "stage": stage,
                        "target_heading": aim,
                        "keys": sorted(keys),
                        "seconds": round(now - started, 2),
                    }
                )
                game.ctx.log(
                    f"{stage}，车位 {point[0]:.3f},{point[1]:.3f}，车头 {heading:.0f}°，"
                    f"目标 {aim:.0f}°，仪表 {kmh if kmh is not None else band}"
                )
                last_log = now
            await asyncio.sleep(0.12)
        else:
            raise TaskError(
                "overworld_v2_gate_approach_timeout", "上坡路段超时", details={"position": point}
            )
    except TaskError as exc:
        exc.details.update(peak_speed_kmh=peak, drive_trace=trace.copy())
        raise
    finally:
        await ctl.release()
        await source.close()
    return peak


@limit_gate_map_reads
async def drive_to_doorstep(game, launch):
    started = time.monotonic()
    peak = await _drive_slope(game, launch)
    game.gate_drive_stage = "门口停车"
    await _brake_to_rest(game, "Space")
    game.gate_map_phase = "final"
    try:
        point, heading = await vehicle_map_fix(game)
    finally:
        game.gate_map_phase = "driving"
    game.ctx.log(f"门口首次停车实测 {point[0]:.4f},{point[1]:.4f}，车头 {heading:.1f}°")
    first_map = game.last_parked_world_map
    try:
        point, heading, moves = await align_parking(
            game, tracked_pose=(point, heading), entrance=True, parking_target=DOORSTEP
        )
    except TaskError as exc:
        exc.details.update(
            first_parked_position=point,
            first_parked_heading=heading,
            peak_speed_kmh=peak,
            drive_trace=game.gate_approach_fixes.copy(),
        )
        if first_map is not None:
            exc.details["first_parked_map"] = await game.capture_evidence(
                f"police_doorstep_first_map_{time.time_ns()}", frame=first_map[2], required=True
            )
        raise
    frame, band = await _parking_hud_after_map(game)
    parked_map = game.last_parked_world_map
    if band != "zero" or not parked_map or parked_map[0] < started or parked_map[1] != point:
        raise TaskError(
            "overworld_v2_gate_stop_unconfirmed",
            "门口停车缺少本轮零速仪表或对应的放大地图",
            details={"position": point, "heading": heading},
        )
    stamp = time.time_ns()
    scene = await game.capture_evidence(f"police_doorstep_{stamp}", frame=frame, required=True)
    map_scene = await game.capture_evidence(
        f"police_doorstep_map_{stamp}", frame=parked_map[2], required=True
    )
    return {
        "gate": point,
        "heading": heading,
        "target": DOORSTEP.point,
        "position_tolerance": DOORSTEP.radius,
        "position_error": distance(point, DOORSTEP.point),
        "stopped": True,
        "stopped_at": time.monotonic(),
        "evidence": scene,
        "map_evidence": map_scene,
        "parking_moves": moves,
        "peak_speed_kmh": peak,
        "fixes": game.gate_approach_fixes,
    }
