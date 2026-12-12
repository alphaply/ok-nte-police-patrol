from __future__ import annotations

import asyncio
import math
import time
from functools import wraps

import cv2

from ...errors import TaskError
from ..overworld.overworld_navigation import map_zoom_controls, reference
from .routes import GATE, Point, RouteLeg, angle_diff_deg, distance
from .vision import (
    centered_road_map_fix,
    cruiser_speed_band,
    detect_wanted_state,
    driver_damage_number,
    large_cruiser_hit,
    south_gate_map_fix,
    stopped_police_meter,
    vehicle_landmark_fix,
    vehicle_minimap_fix,
    vehicle_minimap_step,
)


def limit_gate_map_reads(drive):
    @wraps(drive)
    async def limited(game, *args, **kwargs):
        game.gate_map_reads = {}
        game.gate_entry_fix = None
        game.gate_drive_stage = "警车起步"
        game.gate_approach_fixes = []
        game.gate_obstacle_recoveries = []
        game.gate_reentry_attempts = []
        game.gate_map_phase = "driving"
        try:
            result = await drive(game, *args, **kwargs)
            return {
                **result,
                "obstacle_recoveries": game.gate_obstacle_recoveries,
                "gate_reentry_attempts": game.gate_reentry_attempts,
                "gate_map_reads": dict(game.gate_map_reads),
                "gate_entry_fix": game.gate_entry_fix,
            }
        except TaskError as exc:
            exc.details["gate_map_reads"] = dict(game.gate_map_reads)
            exc.details["gate_entry_fix"] = game.gate_entry_fix
            exc.details["drive_stage"] = game.gate_drive_stage
            exc.details["obstacle_recoveries"] = game.gate_obstacle_recoveries
            exc.details["gate_reentry_attempts"] = game.gate_reentry_attempts
            if game.gate_approach_fixes:
                exc.details["approach_fixes"] = game.gate_approach_fixes[-24:]
            raise
        finally:
            game.gate_map_phase = None

    return limited


async def _capture_failure_evidence(game, label: str, *, frame=None) -> str | None:
    capture = getattr(game, "capture_evidence", None)
    if not callable(capture):
        return None
    try:
        if frame is not None:
            return await capture(label, frame=frame, required=True)
        return await capture(label, fresh=True, required=True)
    except TypeError:
        try:
            return await capture(label)
        except Exception:
            return None
    except Exception:
        return None


async def _capture_parked_failure_map(game, label: str, position: Point | None):
    opened = False
    try:
        frame = await game.frame(fresh=True)
        pixels = reference(frame)
        if not stopped_police_meter(pixels):
            if cruiser_speed_band(pixels) == "unknown":
                return None, None
            await game.input.hold("Space", 0.45)
            frame = await game.frame(fresh=True)
            if not stopped_police_meter(reference(frame)):
                return None, None
        recent = getattr(game, "last_parked_world_map", None)
        if (
            recent
            and position is not None
            and distance(position, recent[1]) <= 0.003
            and time.monotonic() - recent[0] <= 6.0
        ):
            return await _capture_failure_evidence(game, label, frame=recent[2]), recent[2]
        if getattr(game, "gate_map_phase", None):
            return None, None
        await game.press("m", settle=0.55)
        for _ in range(3):
            frame = await game.frame(fresh=True)
            if map_zoom_controls(reference(frame)):
                opened = True
                return await _capture_failure_evidence(game, label, frame=frame), frame
            await asyncio.sleep(0.15)
        if await game.find("都市闲趣", (0.03, 0.84, 0.18, 0.15), contains=True, fresh=True):
            opened = True
            frame = await game.frame(fresh=True)
            return await _capture_failure_evidence(game, label, frame=frame), frame
    except Exception:
        # Missing evidence must preserve the failure that stopped the patrol.
        return None, None
    finally:
        if opened:
            game.vehicle_map_opens = getattr(game, "vehicle_map_opens", 0) + 1
            try:
                await game.press("Escape", settle=0.65)
                pixels = reference(await game.frame(fresh=True))
                if not stopped_police_meter(pixels) and map_zoom_controls(pixels):
                    await game.press("Escape", settle=0.55)
            except Exception:
                pass
    return None, None


async def stop_if_driver_in_danger(game, frame, point, *, blocked_reason=None, repeated_contact=False):
    """Let the car escape an isolated hit; record sustained fire while barely moving."""
    pixels = reference(frame)
    slow = point is not None and cruiser_speed_band(pixels) in ("zero", "1-9")
    large = (getattr(game, "gate_crossing_only", False) or slow) and large_cruiser_hit(pixels)
    hit = large or driver_damage_number(pixels)
    prior = getattr(game, "police_last_vehicle_hit", None)
    now = time.monotonic()
    recent_contact_damage = bool(
        repeated_contact
        and blocked_reason
        and prior
        and point is not None
        and now - prior[0] <= 8.0
        and distance(prior[1], point) <= 0.05
    )
    if not (hit or recent_contact_damage) or not detect_wanted_state(pixels).active:
        return False
    if large and point is not None:
        impacts = [(at, p) for at, p in getattr(game, "gate_large_impacts", []) if now - at <= 20.0]
        if not impacts or now - impacts[-1][0] >= 1.25:
            impacts.append((now, point))
        game.gate_large_impacts = impacts
        stationary_hits = len(impacts) >= 2 and distance(impacts[-2][1], point) <= 0.012
        if (len(impacts) >= 3 or stationary_hits) and slow:
            blocked_reason = "低速下连续遭受大额车损"
    if hit and point is not None:
        game.police_last_vehicle_hit = (now, point)
    first_hit = getattr(game, "police_vehicle_damage", None) is None
    if not first_hit and not blocked_reason:
        return True
    if blocked_reason:
        await game.input.release()
    scene = await game.capture_evidence(
        f"police_vehicle_damage_{time.time_ns()}", frame=frame, required=True
    )
    if first_hit:
        game.police_vehicle_damage = {"scene": scene, "position": point}
        game.ctx.log("观察到警车车身受击")
    if blocked_reason:
        raise TaskError(
            "overworld_v2_driver_danger",
            blocked_reason + "，已确认车身受击，释放按键并立即消星",
            details={"position": point, "scene": scene, "state": {"danger": blocked_reason}},
        )
    return True


async def safe_abort(
    game,
    code: str,
    message: str,
    *,
    evidence_label: str = "overworld_v2_blocked",
    leg: RouteLeg | None = None,
    waypoint_index: int | None = None,
    position: Point | None = None,
    state: dict | None = None,
    capture_map: bool = False,
) -> None:
    """Immediately release all inputs, capture diagnostic evidence, and raise TaskError."""
    input_ctl = getattr(game, "input", None)
    if input_ctl is not None:
        await input_ctl.release()
    paired_evidence = capture_map or leg is not None
    if paired_evidence:
        evidence_label = f"{evidence_label}_{time.time_ns()}"
    evidence = await _capture_failure_evidence(game, evidence_label)
    details = {
        "leg_index": leg.index if leg else None,
        "leg_name": f"{leg.from_name}->{leg.to_name}" if leg else None,
        "terrain": leg.terrain if leg else None,
        "waypoint_index": waypoint_index,
        "position": list(position) if position is not None else None,
        "evidence": evidence,
        "state": state or {},
    }
    if paired_evidence:
        details["map_evidence"], map_frame = await _capture_parked_failure_map(
            game, f"{evidence_label}_map", position
        )
        if map_frame is not None:
            try:
                fix = _world_map_vehicle_fix(reference(map_frame))
                if fix is not None:
                    heading = math.degrees(fix[1]) % 360
                    details["map_pose"] = {"position": list(fix[0]), "heading": heading}
            except Exception:
                # A resume reference is optional and must preserve the original failure.
                pass
    raise TaskError(code, message, details=details)


def _world_map_vehicle_fix(pixels):
    from ..overworld.overworld_patrol import camp_fix

    return centered_road_map_fix(pixels) or south_gate_map_fix(pixels) or camp_fix(pixels)


async def _camp_map_view(game, frame):
    from ..overworld.overworld_patrol import camp_fix, direction_marker

    too_small = False
    for zoom in (0.369, 0.405, 0.448, 0.478):
        await game.tap(0.05, 364 / 1080 if too_small else zoom, settle=0.58)
        frame = await game.frame(fresh=True)
        pixels = reference(frame)
        if direction_marker(pixels, (960, 150)):
            await game.drag((0.48, 0.23), (0.48, 0.65), settle=0.55)
            frame = await game.frame(fresh=True)
        elif direction_marker(pixels, (960, 930)):
            await game.drag((0.48, 0.72), (0.48, 0.32), settle=0.55)
            frame = await game.frame(fresh=True)
        pixels = reference(frame)
        # A .010 parking radius spans fewer than four pixels on the wide map.
        # camp_fix uses an independent atlas calibrated to a width of 1030 px.
        fix = south_gate_map_fix(pixels, min_width=700) or camp_fix(pixels)
        if fix is not None:
            game.last_parked_world_map = time.monotonic(), fix[0], frame
            game.ctx.log("放大地图已按营区尺度和车位箭头配准")
            return fix[0], math.degrees(fix[1]) % 360
        wide = south_gate_map_fix(pixels)
        too_small = wide is not None
        if (
            wide
            and distance(wide[0], GATE) > 0.22
            and game.gate_map_phase in {"recovery", "alignment", "entry"}
        ):
            game.last_parked_world_map = time.monotonic(), wide[0], frame
            game.ctx.log(f"宽图已确认当前位置 {wide[0][0]:.3f},{wide[0][1]:.3f}，位于门前校准区外")
            return wide[0], math.degrees(wide[1]) % 360
    await safe_abort(
        game,
        "overworld_v2_camp_map_unknown",
        "本次地图未同时确认营区边界与车位箭头，已停车留图",
        evidence_label="overworld_v2_camp_map_unknown",
    )


async def vehicle_map_fix(game):
    """Read the north-up map with the vehicle stationary. Close only the verified map."""
    phase = getattr(game, "gate_map_phase", None)
    if phase:
        reads = game.gate_map_reads
        if phase == "driving":
            await safe_abort(
                game,
                "overworld_v2_gate_map_limit",
                "南门行驶中禁止再次开图",
                state={"phase": phase, "map_reads": dict(reads)},
            )
        reads[phase] = reads.get(phase, 0) + 1
    await game.press("m", settle=0.5)
    first_frame = await game.frame(fresh=True)
    first = reference(first_frame)
    if not map_zoom_controls(first) and stopped_police_meter(first):
        await asyncio.sleep(0.18)
        first_frame = await game.frame(fresh=True)
        first = reference(first_frame)
        if not map_zoom_controls(first) and stopped_police_meter(first):
            game.ctx.log("大地图未打开，仪表仍为零速，重发一次 M")
            await game.press("m", settle=0.65)
            first_frame = await game.frame(fresh=True)
            first = reference(first_frame)
    if not map_zoom_controls(first):
        await game.wait_text("都市闲趣", (0.03, 0.84, 0.18, 0.15), contains=True, timeout=3)
        first_frame = await game.frame(fresh=True)
        first = reference(first_frame)
    game.vehicle_map_opens = getattr(game, "vehicle_map_opens", 0) + 1
    game.vehicle_map_visible = True
    try:
        if phase in {"entry", "runup", "doorway", "alignment", "recovery", "final", "final_verify"}:
            return await _camp_map_view(game, first_frame)
        registered = _world_map_vehicle_fix(first) if phase == "road" else centered_road_map_fix(first)
        await game.tap(0.05, 0.369, settle=0.35)
        previous = None
        for attempt in range(7):
            frame = await game.frame(fresh=True)
            pixels = reference(frame)
            sample = pixels[100:975:8, 180:1730:8]
            stable = previous is not None and cv2.norm(sample, previous, cv2.NORM_L1) / sample.size < 0.65
            previous = sample.copy()
            if not stable:
                await asyncio.sleep(0.09)
                continue
            fix = _world_map_vehicle_fix(pixels)
            if fix is not None:
                game.last_parked_world_map = time.monotonic(), fix[0], frame
                game.ctx.log("放大地图视野已稳定，已重新读取车位和车头")
                return fix[0], math.degrees(fix[1]) % 360
            if registered is not None:
                break
            if phase == "road" and attempt >= 2:
                # A saved, zoomed map can place both the road and camp beyond
                # the viewport. Recover from the same opening at a wider scale.
                await game.tap(0.05, 0.53, settle=0.55)
                wide_frame = await game.frame(fresh=True)
                wide_fix = _world_map_vehicle_fix(reference(wide_frame))
                if wide_fix is not None:
                    game.last_parked_world_map = time.monotonic(), wide_fix[0], wide_frame
                    return wide_fix[0], math.degrees(wide_fix[1]) % 360
                break
            await game.drag((0.47, 0.30), (0.47, 0.42), settle=0.35)
            previous = None
        if registered is not None:
            game.last_parked_world_map = time.monotonic(), registered[0], first_frame
            game.ctx.log("放大图未能配准，沿用本次停车时的全图定位")
            return registered[0], math.degrees(registered[1]) % 360
        await safe_abort(
            game,
            "overworld_v2_vehicle_map_unknown",
            "未确认警车在营区地图上的位置",
            evidence_label="overworld_v2_vehicle_map_unknown",
        )
    finally:
        try:
            await game.press("Escape", settle=0.40)
        finally:
            game.vehicle_map_visible = False


def _driving_minimap(pixels):
    return cv2.cvtColor(pixels[50:226, 68:244], cv2.COLOR_BGR2GRAY)


def launch_reference(pixels, pose):
    """Pair the stationary world-map pose with the minimap before the first W."""
    from ..overworld.overworld_patrol import arrow

    mini = _driving_minimap(pixels)
    yaw = arrow(pixels, (156, 138))
    bias = angle_diff_deg(pose[1], math.degrees(yaw)) if yaw is not None else 0.0
    return pose, mini, bias


async def set_patrol_reference(game, position, heading):
    """Calibrate the minimap from a parked patrol starting position."""
    from ..overworld.overworld_patrol import arrow

    game.patrol_landmark_offset = None
    game.patrol_map_anchor = None
    game.gate_previous_mini = None
    game.gate_heading_bias = 0.0
    game.patrol_last_pose_at = None
    for _ in range(8):
        pixels = reference(await game.frame(fresh=True))
        if stopped_police_meter(pixels) and arrow(pixels, (156, 138)) is not None:
            _, game.gate_previous_mini, game.gate_heading_bias = launch_reference(
                pixels, (position, heading)
            )
            game.patrol_map_anchor = position, game.gate_previous_mini
            game.gate_last_fix_at = time.monotonic()
            game.patrol_last_pose_at = game.gate_last_fix_at
            landmark = vehicle_landmark_fix(pixels, with_name=True)
            if landmark and distance(position, landmark[1]) <= 0.04:
                offset = tuple(a - b for a, b in zip(position, landmark[1]))
                game.patrol_landmark_offset = landmark[0], offset
                game.ctx.log(
                    f"停车标定，小地图车位修正 {offset[0]:+.3f},{offset[1]:+.3f}，车头修正 {game.gate_heading_bias:+.0f}°"
                )
            return
        await asyncio.sleep(0.12)


def _checkpoint_motion(before, live, *, max_distance=0.035):
    movement = vehicle_minimap_step(before, live, patrol=True, allow_sparse=True)
    if movement is None or math.hypot(*movement) > max_distance:
        return None
    reverse = vehicle_minimap_step(live, before, patrol=True, allow_sparse=True)
    if reverse is not None and math.hypot(*(a + b for a, b in zip(movement, reverse))) <= 0.005:
        return movement
    return None


def _roadside_pose(pixels):
    from ..overworld.overworld_patrol import arrow

    point = (
        vehicle_landmark_fix(pixels)
        or vehicle_minimap_fix(pixels, (0.28, 1.56), radius=0.19)
        or vehicle_minimap_fix(pixels, (0.573, 1.520), radius=0.16)
    )
    chassis = arrow(pixels, (156, 138))
    if point is not None and chassis is not None:
        return point, math.degrees(chassis) % 360
    return None


async def _brake_to_rest(game, key, *, observe_frame=None):
    ctl = game.input
    await ctl.key_down(key)
    try:
        if observe_frame is None:
            await asyncio.sleep(0.4)
        started = time.monotonic()
        for _ in range(16 if observe_frame else 12):
            frame = await game.frame(fresh=True)
            stopped = reference(frame)
            if getattr(game, "police_pickup_position", None) is not None:
                await stop_if_driver_in_danger(game, frame, None)
            if observe_frame is not None:
                await observe_frame(frame)
                if time.monotonic() - started < 0.4:
                    await asyncio.sleep(0.08)
                    continue
            if stopped_police_meter(stopped):
                return stopped
            await asyncio.sleep(0.12)
    finally:
        await ctl.key_up(key)
    await safe_abort(
        game,
        "overworld_v2_reverse_stop",
        "制动后未读到零速仪表",
        evidence_label=f"police_brake_stop_{time.time_ns()}",
    )


async def patrol_start_taps(ctl, steer=None, count=8, *, seconds=0.15):
    """Start a stationary cruiser with the tap train measured at the southwest barracks."""
    try:
        if steer:
            await ctl.key_down(steer)
        for index in range(count):
            await ctl.hold("w", seconds)
            if index + 1 < count:
                await asyncio.sleep(0.06)
    finally:
        if steer:
            await ctl.key_up(steer)


async def pulse_throttle(
    game,
    throttle_sec: float,
    coast_sec: float,
    *,
    steer_key: str | None = None,
    steer_seconds: float = 0.14,
) -> None:
    """Execute one slow `慢慢挪` pulse (`W` hold + coast) so nearby mobs flee peacefully."""
    ctl = game.input
    game.last_parked_world_map = None
    if getattr(game, "police_first_gas_at", None) is None:
        game.police_first_gas_at = time.monotonic()
    await ctl.key_down("w")
    try:
        if steer_key in {"a", "d"}:
            await ctl.hold(steer_key, min(throttle_sec, steer_seconds))
            remaining = max(0.0, throttle_sec - min(throttle_sec, steer_seconds))
            if remaining > 0:
                await asyncio.sleep(remaining)
        else:
            await asyncio.sleep(throttle_sec)
    finally:
        await ctl.key_up("w")
    if coast_sec > 0:
        await asyncio.sleep(coast_sec)
