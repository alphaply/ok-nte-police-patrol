from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import replace
from itertools import count

import cv2
import numpy as np

from ...combat.combat_capture import TILES
from ...combat.combat_hud import red_health_bar
from ...common.exit_dialog import ExitDialog, tutorial_card
from ...common.party import (
    SLOT_Y,
    close_party,
    enable_selected,
    focus_preset,
    open_party,
    prepare_combat_party,
    read_party,
)
from ...common.visual import GameFrame, normalized_text
from ...errors import TaskError
from ...options import BOARD, CHECK
from ..overworld.overworld_field import field_hud, minimap
from ..overworld.overworld_minimap import minimap_position
from ..overworld.overworld_navigation import (
    DRIVE_HELP,
    autodrive,
    clear_quest,
    mount,
    reference,
    track_ground,
    untrack_ground,
)
from .camp_drive import WAIT_SECONDS, cruise_circuit
from .doorstep import launch_toward_west
from .driving import CruiseResult
from .routes import DEMO_CIRCUIT_REVISION, build_demo_route, distance
from .south_gate import _parking_hud_after_map
from .vehicle_control import (
    _brake_to_rest,
    _roadside_pose,
    launch_reference,
    safe_abort,
    set_patrol_reference,
    vehicle_map_fix,
)
from .vision import (
    DOOR_TILE,
    F1_GUIDE_TITLE_ROI,
    F1_TUTORIAL_LIST_ROI,
    F1_TUTORIAL_TAB_ROI,
    INTERACT_ROI,
    PHONE_MENU_ROI,
    TIME_CONFIRM_ROI,
    TIME_DIAL_OCR_ROI,
    TIME_TITLE_ROI,
    WANTED_BANNER_ROI,
    beside_rear_wheel,
    bike_offset,
    clock_target_point,
    close_front_fender_side,
    detect_tutorial_screen,
    detect_wanted_state,
    drive_scroll_direction,
    filter_drive_interaction,
    find_cruiser,
    flashing_roof_vehicle,
    front_door_landmark,
    highlighted_interaction_y,
    interaction_bar_visible,
    match_scouted_body,
    melee_flag_offset,
    melee_minimap,
    melee_offset,
    nearby_vehicle,
    parse_time_display,
    patrol_indicator_side,
    police_driver_hud,
    police_driver_meter,
    positive_police_speed,
    read_party_vitality,
    rear_plate_visible,
    recover_unboxed_body,
    road_cross_section,
    road_geometry,
    road_view_changed,
    scenery_shift,
    selected_drive_row,
    selected_drive_tile,
    stealth_ready,
    stopped_police_meter,
    track_cruiser,
    vehicle_candidates,
    wanted_from_corner,
)

POLICE_NO_CAR_SECONDS = 60.0
POLICE_BODY_REFERENCE_SECONDS = 15.0
POLICE_BOARDING_LIMIT_SECONDS = 120.0
# A nominal 45° input can move the road by a small fraction of a screen on
# Windows. Allow a longer sweep on low sensitivity, even without a cone fix.
SWEEP_MIN_WIDTHS = 3.0
SWEEP_MAX_TURNS = 30


async def _log(game, msg: str) -> None:
    log_fn = getattr(getattr(game, "ctx", None), "log", None)
    if callable(log_fn):
        log_fn(msg)


async def wait_at_central_parking(game, leg, position):
    # The final map has been measured and closed. Give the last patrol point its
    # full dwell in the driving world before any caller can open the tutorial.
    await _brake_to_rest(game, "Space")
    started = time.monotonic()
    stopped_at = time.time()
    await _log(game, f"中央终点已确认零速，在驾驶画面停留 {WAIT_SECONDS:.0f} 秒")
    await asyncio.sleep(WAIT_SECONDS)
    frame = await game.frame(fresh=True)
    if not stopped_police_meter(reference(frame)):
        frame, band = await _parking_hud_after_map(game)
        if band != "zero":
            await safe_abort(
                game,
                "overworld_v2_patrol_end_unconfirmed",
                "中央终点等候结束时未确认零速",
                leg=leg,
                position=position,
            )
    elapsed = time.monotonic() - started
    ended_at = time.time()
    scene = await game.capture_evidence(f"police_final_hold_{time.time_ns()}", frame=frame, required=True)
    await _log(game, f"中央终点已停满 {elapsed:.1f} 秒")
    detour = getattr(game, "camp_ramp_detour", None) or {}
    return {
        "leg": leg.index,
        "waypoint": detour.get("final_waypoint", len(leg.points) - 1),
        "maneuver": "final_stop",
        "position": position,
        "stopped_utc_epoch": stopped_at,
        "completed_utc_epoch": ended_at,
        "stationary_seconds": round(elapsed, 3),
        "evidence": scene,
    }


def pickup_member(game):
    return getattr(game, "police_pickup_member", None) or (1, "残虹")


def uses_pickup_stealth(game):
    return pickup_member(game)[1] == "残虹" and getattr(game, "police_allow_stealth", True)


async def select_pickup_member(game):
    slot, name = pickup_member(game)
    for attempt in range(3):
        vitality = read_party_vitality(reference(await game.frame(fresh=True)))
        if vitality.active_slot == slot:
            return
        if attempt < 2:
            await game.press(str(slot), settle=0.45)
    await safe_abort(game, "overworld_v2_character_unconfirmed", f"未确认{name}已在场")


async def verify_canhong_party(game, settings):
    member = settings.member_slot
    state = await open_party(game)
    current = [state.slot] if state.active and state.slot else []
    if settings.team_slot:
        presets = [settings.team_slot]
    elif settings.auto_find:
        presets = list(dict.fromkeys([*current, *range(1, len(SLOT_Y) + 1)]))
    else:
        presets = current
    observed = {}
    try:
        for slot in presets:
            state = await focus_preset(game, slot)
            try:
                party = await read_party(game, require_full=False, require_active=state.active, slot=slot)
            except TaskError as error:
                if error.code not in {"combat_party_unreadable", "party_members_unreadable"}:
                    raise
                continue
            observed[slot] = party["members"]
            if party["members"][member - 1 : member] != ["残虹"]:
                continue
            if not state.active:
                await enable_selected(game, state)
                party = await read_party(game, require_full=False, require_active=True, slot=slot)
                if party["members"][member - 1 : member] != ["残虹"]:
                    await safe_abort(
                        game,
                        "overworld_v2_canhong_mismatch",
                        f"启用第 {slot} 队后未确认 {member} 号位残虹",
                        state={"party": party},
                    )
            await game.capture_evidence("combat_party", fresh=False)
            break
        else:
            target = f"第 {settings.team_slot} 队" if settings.team_slot else "现有编队"
            await safe_abort(
                game,
                "overworld_v2_canhong_mismatch",
                f"{target}未读到 {member} 号位残虹",
                evidence_label="police_party_mismatch",
                state={"presets": observed},
            )
    except TaskError as error:
        if error.code.startswith(("party_", "combat_party_", "overworld_v2_canhong_")):
            await close_party(game)
        raise
    await close_party(game)
    game.police_pickup_member = member, "残虹"
    await _log(game, f"已核对第 {party['slot']} 队，{member} 号位残虹")
    return party


async def stage_prepare(game, *, settings) -> dict:
    """Teleport to the south phone booth, confirm the preset and switch to the field member."""
    game.police_allow_stealth = settings.has_canhong
    member_slot = None if settings.has_canhong else settings.member_slot
    await _log(game, f"{settings.start}, 核对编队与 {settings.member_slot} 号位")
    await game.dismiss_reward()
    if await game.find("使用复活道具", (0.25, 0.16, 0.50, 0.16), fresh=True, score=0.90):
        await game.click_text("取消", (0.18, 0.58, 0.36, 0.22), timeout=4)
    if await game.find("下车", DRIVE_HELP, contains=True, fresh=True):
        raise TaskError("on_vehicle", "请先停车并下车，再从大世界启动")
    detention_info = None
    from .detention import detention_entry, leave_detention

    if await detention_entry(game):
        if settings.mode == CHECK:
            raise TaskError("detention_manual", "核对模式不会办理出狱，请手动处理")
        await _log(game, "检测到拘留所, 核对出狱设置")
        detention_info = await leave_detention(game, teleport=True)

    inherited_wanted = None
    if settings.mode != CHECK:
        try:
            await clear_quest(game)
        except TaskError as error:
            if error.code != "overworld_quest_unknown" or not await game.find(
                "通缉状态", (0.46, 0.87, 0.51, 0.11), contains=True, fresh=True
            ):
                raise
            await _log(game, "任务页显示上次留下的通缉，先通过角色教学消星，再传送电话亭")
            await game.press("Escape", settle=0.4)
            inherited_wanted = await stage_clear_wanted_via_tutorial(game, from_wanted_road=True)
            await clear_quest(game)
    phone = "active" if detention_info is not None and detention_info.get("phone") == "active" else None
    if phone is None:
        phone = await game.start_from_booth()
    if phone == "locked":
        return {"detention": detention_info, "phone": phone, "arrival": None}

    if member_slot:
        party = await prepare_combat_party(game, settings.team_slot, member_slot=member_slot)
        members = party["members"]
        if len(members) < member_slot or not members[member_slot - 1]:
            raise TaskError(
                "overworld_v2_member_missing",
                f"第 {party['slot']} 队未读到 {member_slot} 号位角色",
                details={"party": party},
            )
        name = members[member_slot - 1]
        game.police_pickup_member = member_slot, name
    else:
        party = await verify_canhong_party(game, settings)
    slot, actor = pickup_member(game)
    members = party.get("members", [])
    canhong_slot = next((i for i, value in enumerate(members, 1) if value == "残虹"), None)
    roster_complete = len(members) == 4 and all(members)
    selection = {
        "team_slot": party["slot"],
        "slot": slot,
        "name": actor,
        "canhong_slot": canhong_slot,
        "roster_complete": bool(roster_complete),
        "stealth": uses_pickup_stealth(game),
    }
    game.police_party_selection = selection
    canhong = (
        f"残虹在 {canhong_slot} 号位"
        if canhong_slot
        else ("队内无残虹" if roster_complete else "未读到残虹")
    )
    await _log(
        game,
        f"第 {party['slot']} 队 · 操控 {slot} 号{actor} · {canhong} · "
        + ("隐身取车" if selection["stealth"] else "直接取车"),
    )
    await select_pickup_member(game)
    result = {
        "detention": detention_info,
        "party": party,
        "phone": phone,
        "arrival": "演训场南侧电话亭",
        "party_selection": selection,
    }
    if member_slot:
        result["field_member"] = {
            "slot": member_slot,
            "name": name,
            "scene": await game.capture_evidence(
                f"police_field_member_{time.time_ns()}", fresh=True, required=True
            ),
        }
    if inherited_wanted is not None:
        result["inherited_wanted"] = inherited_wanted
    return result


async def stage_flag_and_camp(game) -> dict:
    await _log(game, "追踪废弃演训场，在 v1 公路停车点下车")
    await track_ground(game, reuse_guidance=True)
    await mount(game, recover_spawn=True, booth_strafe_seconds=game.options.strafe)
    await autodrive(game)
    pixels = reference(await game.frame(fresh=True))
    if not field_hud(pixels):
        await safe_abort(game, "overworld_v2_parking_unknown", "停车后未确认角色已下车")
    parking = await game.capture_evidence(f"police_parking_{time.time_ns()}", fresh=False, required=True)
    await _log(game, f"已在演训场停车点下车，保存现场 {parking}")
    await _log(game, "打开大地图，选择废弃演训场并取消目的地追踪")
    try:
        await untrack_ground(game)
    except TaskError as exc:
        await _log(game, f"取消演训场追踪未完成：{exc.message}")
        await game.ensure_map()
        raise
    await _log(game, "已核对废弃演训场目的地追踪关闭，开始步行准备")
    return {"parking": "废弃演训场公路停车点", "evidence": parking}


async def stage_set_camp_time(
    game, *, target_hour: int = 10, weather: str | None = None, daylight=False
) -> dict:
    """Stage 3: open phone `时间系统`, drag clock clockwise to `target_hour`:00, optional weather, confirm."""
    if daylight:
        target_hour = 12
        weather = "晴"
    await _log(
        game,
        f"v2 时间同步：打开手机时间系统，调整至 {target_hour:02d}:00"
        + (f"（{weather}）" if weather else ""),
    )
    if not await game.find("时间系统", TIME_TITLE_ROI, contains=True, fresh=True):
        clock_app = await game.find("时间系统", PHONE_MENU_ROI, contains=True, fresh=False)
        if not clock_app:
            await game.phone()
            clock_app = await game.wait_text("时间系统", PHONE_MENU_ROI, contains=True, timeout=8)
        await game.tap(clock_app.x, clock_app.y - 0.06, settle=0.9)
        await game.wait_text("时间系统", TIME_TITLE_ROI, contains=True, timeout=8)

    if weather:
        weather_hit = await game.find(weather, (0.15, 0.82, 0.56, 0.14), contains=True, fresh=True)
        if weather_hit is None and daylight:
            weather_hit = await game.wait_text(weather, (0.15, 0.82, 0.56, 0.14), contains=True, timeout=6)
        if weather_hit is not None:
            await game.tap(weather_hit.x, weather_hit.y, settle=0.45)

    dial_center = (0.50, 0.47)
    dial_rx = 0.125
    dial_ry = dial_rx * 16.0 / 9.0

    def _within_target(obs: tuple[int, int] | None) -> bool:
        if obs is None:
            return False
        obs_min = obs[0] * 60 + obs[1]
        if daylight:
            return obs == (12, 0)
        tgt_min = (target_hour % 24) * 60
        diff = abs(obs_min - tgt_min)
        return min(diff, 1440 - diff) <= 30

    observed_time = parse_time_display(await game.texts(TIME_DIAL_OCR_ROI, fresh=True))
    for _ in range(10):
        if _within_target(observed_time):
            break
        if observed_time is not None:
            current_hour = observed_time[0] + observed_time[1] / 60.0
            cw_hours = (target_hour - current_hour) % 24.0
            step_hours = min(5.0, cw_hours)
            start_pt = clock_target_point(current_hour, center=dial_center, rx=dial_rx, ry=dial_ry)
            end_pt = clock_target_point(
                (current_hour + step_hours) % 24.0, center=dial_center, rx=dial_rx, ry=dial_ry
            )
            if daylight and step_hours == cw_hours:
                # The dial center falls between pixels. Select the first pixel of noon.
                end_pt = (end_pt[0] + 1 / 1920, end_pt[1])
            await game.drag(start_pt, end_pt, settle=0.55)
        else:
            target_pt = clock_target_point(target_hour, center=dial_center, rx=dial_rx, ry=dial_ry)
            await game.tap(target_pt[0], target_pt[1], settle=0.55)
        time_hits = await game.texts(TIME_DIAL_OCR_ROI, fresh=True)
        observed_time = parse_time_display(time_hits)
        if _within_target(observed_time):
            break

    if not _within_target(observed_time):
        await safe_abort(
            game,
            "overworld_v2_time_sync_failed",
            f"未能将时间系统调整为 {target_hour:02d}:00",
            evidence_label="overworld_v2_time_failed",
            state={"observed_time": observed_time, "target_hour": target_hour},
        )

    confirmed = False
    if await game.find("确认", TIME_CONFIRM_ROI, contains=True, fresh=True):
        await game.click_text("确认", TIME_CONFIRM_ROI, contains=True, timeout=6, settle=1.0)
        confirmed = True
    # The clock can ignore close inputs throughout its time-change animation.
    close_deadline = time.monotonic() + (30 if confirmed else 8)
    while time.monotonic() < close_deadline:
        if field_hud(reference(await game.frame(fresh=True))):
            await asyncio.sleep(0.30)
            if field_hud(reference(await game.frame(fresh=True))):
                break
            continue
        # Escape closes both the clock and the phone. The clock's visible ×
        # has ignored mouse clicks in the cloud client even after the animation.
        await game.press("Escape", settle=0.7)
    else:
        await safe_abort(
            game,
            "map_not_ready",
            "调时后未确认已返回大世界",
            evidence_label="overworld_v2_time_exit_failed",
        )
    return {
        "target_hour": target_hour,
        "weather": weather,
        "observed_time": list(observed_time),
        "confirmed": confirmed,
    }


async def _read_wanted_frame(game) -> tuple[bool, int, np.ndarray]:
    pixels = reference(await game.frame(fresh=True))
    wanted = detect_wanted_state(pixels)
    return wanted.active, wanted.stars, pixels


def _has_npc_interact(hits) -> bool:
    """Return True when the HUD `F 飞鸟` interaction bar is visible (rejecting distant overhead nameplates)."""
    excluded = ("配合调查", "调查", "驾驶", "乘坐", "下车")
    valid = [h for h in hits if h.score >= 0.65]
    texts = [normalized_text(h.text) for h in valid]
    if any(any(bad in t for bad in excluded) for t in texts):
        return False
    for h, t in zip(valid, texts):
        if "飞鸟" in t and "夜鸮" not in t and "队长" not in t:
            # Fixed HUD `F 飞鸟` pill sits around x in [0.56, 0.70], y in [0.50, 0.63];
            # distant world-space floating nameplates appear above y=0.50 or alongside `「夜鸮」队长`.
            if (
                0.56 <= h.x <= 0.70
                and 0.50 <= h.y <= 0.63
                and not any("夜鸮" in other or "队长" in other for other in texts)
            ):
                return True
    return False


def _minimap_heading_deg(pixels: np.ndarray) -> float | None:
    """Estimate current player heading (0=North, 90=East) from the yellow minimap arrow (head - tail)."""
    from .vision import minimap_arrow_heading

    return minimap_arrow_heading(pixels)


async def _turn_camera(ctl, total_dx: float) -> None:
    """Send relative horizontal mouse movement in safe ±100px pulses (Welink drops/clips huge deltas)."""
    remaining = float(total_dx)
    while abs(remaining) >= 4.0:
        step = max(-100.0, min(100.0, remaining))
        await ctl.move_relative(int(round(step)), 0)
        remaining -= step
        if abs(remaining) >= 4.0:
            await asyncio.sleep(0.04)


async def _turn_camera_deg(game, delta_deg: float) -> None:
    """Send a nominal turn. Only the observed scene can confirm movement."""
    await _turn_camera(game.input, delta_deg * game.options.camera_scale)


STAR_TO_STEALTH_SECONDS = 17.0
# Calibrated at the fixed pickup approach: feet immediately right of the dashed stripe.
PICKUP_ROAD_OFFSET = 3.5
PICKUP_ROAD_TOLERANCE = 1.0
CAMP_WALK = (("w", 16.4), ("d", 0.43), ("w", 0.51))


def jump_direction(offset, previous):
    # From the v1 stop the camera faces west. W/S travel west/east and D/A north/south.
    if offset is None or max(map(abs, offset)) < 1.5:
        return {"w": "s", "s": "w", "a": "d", "d": "a"}[previous]
    dx, dy = offset
    if abs(dx) >= abs(dy):
        return "s" if dx > 0 else "w"
    return "a" if dy > 0 else "d"


async def _wanted_banner(game, pixels):
    hits = await game.texts(WANTED_BANNER_ROI, fresh=True)
    return wanted_from_corner(pixels, banner_hits=hits)


async def walk_from_parking(game):
    ctl = game.input
    key, seconds = CAMP_WALK[0]
    await _log(game, f"从停车点去飞鸟，W 直行 {seconds:.1f} 秒，途中跳三次，再向右微调、短步上前")
    await ctl.key_down(key)
    try:
        start = time.monotonic()
        for jump_at in (5.0, 11.0, 16.0):
            await asyncio.sleep(max(0.0, start + jump_at - time.monotonic()))
            await ctl.hold("Space", 0.08)
        await asyncio.sleep(max(0.0, start + seconds - time.monotonic()))
    finally:
        await ctl.key_up(key)
    for key, seconds in CAMP_WALK[1:]:
        await ctl.hold(key, seconds)


async def close_to_feiniao(game, pixels):
    steps = []
    for attempt in range(4):
        offset = melee_flag_offset(pixels, attack_side=True)
        if attempt == 3 or offset is None or max(map(abs, offset)) <= 2.5:
            break
        key = jump_direction(offset, "w")
        seconds = min(2.1, (max(map(abs, offset)) - 1) / 6.0)
        await game.input.hold(key, seconds)
        steps.append((key, round(seconds, 2)))
        await asyncio.sleep(0.16)
        pixels = reference(await game.frame(fresh=True))
    near = _has_npc_interact(await game.texts((0.56, 0.49, 0.15, 0.15)))
    return pixels, steps, near


async def stage_trigger_wanted(game, *, method="npc_attack", from_parking=True, align_endpoint=False):
    if method != "npc_attack":
        raise ValueError("警车版仅支持 npc_attack")
    if not field_hud(reference(await game.frame(fresh=True))):
        await game.ensure_map()
    if align_endpoint:
        wanted, stars, pixels = await _read_wanted_frame(game)
        if not wanted:
            wanted = (await _wanted_banner(game, pixels)).active
        if wanted:
            game.police_star_at = time.monotonic()
            await _log(game, "终点恢复：当前已经通缉，直接按 A 回公路")
            return await _return_from_feiniao(game, time.time_ns(), method, None, 0, stars or 1)
    await select_pickup_member(game)
    ctl = game.input
    try:
        if from_parking:
            await walk_from_parking(game)
        if not from_parking and not align_endpoint:
            if not _has_npc_interact(await game.texts(INTERACT_ROI, fresh=True)):
                await safe_abort(game, "overworld_v2_npc_interact_missing", "未确认自由起点的飞鸟交互")
        token = time.time_ns()
        npc = await game.capture_evidence(f"police_{token}_feiniao", fresh=True)
        active, stars, pixels = await _read_wanted_frame(game)
        if active:
            await safe_abort(game, "overworld_v2_already_wanted", "开始跳攻前已有通缉星")
        corrections = []
        name = pickup_member(game)[1]
        direct = not uses_pickup_stealth(game)
        near_prompt = not from_parking and not align_endpoint
        approach = {"flag_at_walk_end": melee_flag_offset(pixels)}
        if from_parking or align_endpoint:
            if direct:
                pixels, corrections, near_prompt = await close_to_feiniao(game, pixels)
            else:
                near_prompt = align_endpoint and _has_npc_interact(
                    await game.texts(INTERACT_ROI, fresh=True)
                )
                offset = approach["flag_at_walk_end"]
                if not near_prompt and offset is not None and max(map(abs, offset)) > 14:
                    key = jump_direction(offset, "s")
                    seconds = min(0.40, (max(map(abs, offset)) - 10) * 0.04)
                    await ctl.hold(key, seconds)
                    corrections.append((key, round(seconds, 2)))
                    pixels = reference(await game.frame(fresh=True))
        approach.update(
            steps=list(corrections), named_interaction=near_prompt, flag_at_attack=melee_flag_offset(pixels)
        )
        if direct:
            approach["scene"] = await game.capture_evidence(f"police_{token}_attack_position", fresh=False)
        await _log(
            game,
            f"近旗补步 {len(corrections)} 次，" + ("已看到飞鸟交互" if near_prompt else "按小地图旗标就位"),
        )

        from ...combat.combat_capture import VideoTileSource

        source = VideoTileSource(game, capture_key="__ntePoliceJump")
        source.set_extra_regions({"corner": (0, 0, 275, 290)}, include_combat=False)
        origin = melee_minimap(pixels)
        start_offset = melee_flag_offset(pixels, attack_side=direct) or (0, 0)
        if direct:
            approach["attack_side_offset"] = start_offset
        offset = start_offset

        async def watch_star():
            nonlocal offset
            next_banner = time.monotonic() + 2
            while True:
                sample = await source.capture()
                if sample is not None:
                    corner = sample.tile("corner")
                    state = wanted_from_corner(corner)
                    if not state.active and time.monotonic() >= next_banner:
                        state = await _wanted_banner(game, corner)
                        next_banner = time.monotonic() + 2
                    if state.active:
                        game.police_star_at = time.monotonic()
                        return state.stars
                    offset = melee_flag_offset(corner, attack_side=direct)
                    if offset is None:
                        drift = melee_offset(origin, corner)
                        offset = (
                            tuple(a + b for a, b in zip(start_offset, drift)) if drift is not None else None
                        )
                await asyncio.sleep(0.06)

        await _log(game, f"已到攻击位置，{name}开始连续跳 A")
        monitor = asyncio.create_task(watch_star())
        direction = "s"
        count = 0
        attack_started = time.monotonic()
        try:
            next_progress = time.monotonic() + 5
            last_correction_at = -3
            while not monitor.done() and time.monotonic() - attack_started < 50:
                if time.monotonic() >= next_progress:
                    await _log(game, f"{name}已跳攻 {count} 次，尚未确认一星，继续攻击")
                    next_progress = time.monotonic() + 5
                if (
                    count - last_correction_at >= 3
                    and offset is not None
                    and max(map(abs, offset)) > (8 if direct else 17)
                ):
                    key = jump_direction(offset, direction)
                    distance = max(map(abs, offset))
                    seconds = (
                        min(0.65, (distance - 3) / 6.0) if direct else min(0.45, (distance - 12) * 0.045)
                    )
                    await _log(game, f"跳攻后偏离旗标，按 {key.upper()} {seconds:.2f} 秒回旗")
                    await ctl.key_down(key)
                    try:
                        await asyncio.wait({monitor}, timeout=seconds)
                    finally:
                        await ctl.key_up(key)
                    await asyncio.wait({monitor}, timeout=0.12)
                    corrections.append((key, round(seconds, 2)))
                    last_correction_at = count
                    continue
                direction = (
                    "w"
                    if direct and offset is not None and max(map(abs, offset)) <= 2.5
                    else jump_direction(offset, direction)
                )
                await ctl.key_down(direction)
                try:
                    await ctl.hold("Space", 0.06)
                    await asyncio.sleep(0.08)
                    if monitor.done():
                        break
                    await game.attack(0.055)
                    count += 1
                finally:
                    await ctl.key_up(direction)
                await asyncio.wait({monitor}, timeout=0.28)
            if not monitor.done():
                await asyncio.wait({monitor}, timeout=0.45)
            active = monitor.done()
            stars = monitor.result() if active else 0
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            await source.close()
        if not active:
            active, stars, pixels = await _read_wanted_frame(game)
            if not active:
                fallback = await _wanted_banner(game, pixels)
                active, stars = fallback.active, fallback.stars
            if active:
                game.police_star_at = time.monotonic()
        if not active:
            await safe_abort(
                game,
                "overworld_v2_wanted_unconfirmed",
                "飞鸟跳攻后未确认一星，已停止攻击",
                state={"npc": npc, "jump_attacks": count, "approach": approach, "last_offset": offset},
            )
        attack_seconds = round(time.monotonic() - attack_started, 2)
        result = await _return_from_feiniao(game, token, method, npc, count, stars)
        result["endpoint_corrections"] = corrections
        result["approach"] = approach
        result["attack_seconds"] = attack_seconds
        return result
    finally:
        await ctl.release()


async def _return_from_feiniao(game, token, method, npc, count, stars):
    ctl = game.input
    star_frame = await game.frame(fresh=True)
    reason = f"{pickup_member(game)[1]}第 {count} 次跳攻拿到一星" if count else "恢复现场已通缉"
    await _log(game, f"{reason}，按 A 2.95 秒返回路肩")
    await ctl.hold("a", 2.95)
    await _log(game, "回路肩 A 已松开，核对公路位置")
    road_at = time.monotonic()
    star = await game.capture_evidence(f"police_{token}_one_star", frame=star_frame, required=True)
    await asyncio.sleep(0.18)
    previous_video = None
    corrections = 0
    road = None
    aligned = False
    for observation in range(8):
        frame = await game.frame(fresh=True)
        pixels = reference(frame)
        number = getattr(frame, "video_frames", None)
        fresh = number is None or number != previous_video
        previous_video = number
        road = road_geometry(pixels) if fresh else None
        if road is not None:
            ground = cv2.cvtColor(pixels[772:874, 760:1160], cv2.COLOR_BGR2HSV)
            grass = cv2.inRange(ground, (30, 50, 35), (90, 255, 255)).mean() > 110
            error = road[1] - PICKUP_ROAD_OFFSET
            if abs(error) <= PICKUP_ROAD_TOLERANCE and not grass:
                aligned = True
                break
        if observation == 7 or time.monotonic() - getattr(game, "police_star_at", road_at) >= 12.5:
            break
        if road is not None:
            key = "a" if error > 0 else "d"
            # On the fixed approach .45 s moved the minimap offset by 2.7 px.
            seconds = 0.45 if grass else min(0.55, max(0.14, abs(error) * 0.14))
            await _log(game, f"白线站位偏移 {road[1]:+.1f}，按 {key.upper()} {seconds:.2f} 秒微调")
            await ctl.key_down(key)
            try:
                if grass:
                    await ctl.hold("Space", 0.08)
                await asyncio.sleep(seconds)
            finally:
                await ctl.key_up(key)
            corrections += 1
            road_at = time.monotonic()
        await asyncio.sleep(0.18)
    scene = await game.capture_evidence(f"police_{token}_road_position", frame=frame, required=not aligned)
    if not aligned:
        await ctl.release()
        await _log(game, "未确认白线偏右站位，已松键并保存现场，进入试用消星")
        recovery = await stage_clear_wanted_via_tutorial(game, from_wanted_road=True)
        raise TaskError(
            "overworld_v2_return_road_missing",
            "未确认白线偏右站位",
            details={"road": road, "scene": scene, "star": star, "recovery": recovery},
        )
    await _log(game, f"白线偏右站位已确认，小地图距中心线 {road[1]:+.1f} 像素")
    game.police_road_at = road_at
    return {
        "method": method,
        "endpoint_corrections": [],
        "npc": npc,
        "star": star,
        "jump_attacks": count,
        "stars": stars,
        "at_road": True,
        "road_axis": road[0],
        "road_offset": road[1],
        "road_scene": scene,
        "road_corrections": corrections,
    }


def _drive_choice_ready(hits, choice, *, car):
    if car is None or car.area_fraction < 0.018:
        return False
    drive = choice.drive_hit
    if drive is None:
        return False
    if any(
        normalized_text(hit.text).lower() == "f" and hit.score >= 0.7 and abs(hit.y - drive.y) < 0.013
        for hit in hits
    ):
        return True
    return False


async def _scan_road_sector(
    game, before, side, degrees=45, *, cruiser=None, return_view=None, check_health=None
):
    from .motion import cone_change

    last_video_frame = getattr(getattr(game, "current", None), "video_frames", None)
    degrees = min(45, max(6, abs(degrees)))
    await _turn_camera_deg(game, side * degrees)
    await _log(game, f"镜头输入已发送，目标向{'右' if side > 0 else '左'} {degrees:.0f}°")
    if cruiser is None and return_view is None and degrees == 45:
        # Sample after the last mouse pulse has had time to reach the game.
        await asyncio.sleep(0.12)
    # A guardrail or sign can hide the original landmarks halfway through a turn.
    previous = None
    local_motion = 0.0
    direct = getattr(game, "police_allow_stealth", None) is False
    recent = deque(maxlen=5 if direct else 3)
    tracked = None
    road = road_cross_section(before)
    last_cone_turn = None
    shift = None
    samples = 0
    # Keep the six-image budget for distinct observations. A slow stream can
    # return the last pre-turn frame several times after the mouse input.
    for attempt in range(12):
        if attempt:
            await asyncio.sleep(0.15 if attempt >= 4 else 0.10)
        frame = await game.frame(fresh=True)
        number = getattr(frame, "video_frames", None)
        if number is not None and number == last_video_frame:
            continue
        last_video_frame = number
        samples += 1
        after = frame
        pixels = reference(after)
        if check_health is not None:
            await check_health(read_party_vitality(pixels), frame)
        if selected_drive_row(pixels):
            return after
        if return_view is not None:
            shift = scenery_shift(return_view, pixels)
            if shift is not None and abs(shift) <= 0.025:
                await _log(game, f"已对回找车前的路景，横向误差 {shift:+.1%} 屏宽")
                return after
            if samples >= 6:
                break
            continue
        shift = scenery_shift(before, pixels)
        if shift is None and previous is not None:
            step = scenery_shift(previous, pixels)
            local_motion = 0.0 if step is None else local_motion + step
            shift = local_motion if step is not None else None
        else:
            local_motion = shift or 0.0
        if (cruiser is not None or direct) and previous is not None:
            recent.append(previous)
        previous = pixels
        if shift is not None and -side * shift >= min(0.025, degrees * 0.001):
            await _log(game, f"画面已确认镜头移动，路景横移 {shift:+.1%}")
            return after
        if cruiser is not None:
            tracked = track_cruiser(before, pixels, cruiser)
            if tracked is not None:
                shift_x = tracked.center[0] - cruiser.center[0]
                if -side * shift_x >= min(0.025, degrees * 0.001):
                    await _log(game, f"已确认同一警车在新画面横移 {shift_x:+.1%}，继续找车门")
                    return after
        if road:
            current = road_cross_section(pixels)
            turn = cone_change(before, pixels) if current and abs(current[1] - road[1]) <= 2.5 else None
            if turn is None or not degrees * 0.4 <= side * turn <= min(115.0, degrees * 2.6):
                last_cone_turn = None
            elif last_cone_turn is not None and abs(turn - last_cone_turn) <= 15.0:
                await _log(game, "路景受遮挡，小地图视锥已连续确认扫视方向，继续找车门")
                return after
            else:
                last_cone_turn = turn
        if samples >= 6:
            break
    if not samples:
        await safe_abort(
            game,
            "overworld_v2_camera_stalled",
            "扫视后未收到新的视频帧",
            state={"requested_degrees": side * degrees, "video_frame": last_video_frame},
        )
    visible = (find_cruiser(pixels, None, reversed(recent)) if recent else find_cruiser(pixels)) or tracked
    if visible is not None:
        game.police_car_after_scan = visible
        await _log(game, "新画面仍见警车，按车身位置直接靠近前门")
        return after
    if return_view is not None:
        await safe_abort(
            game,
            "overworld_v2_camera_stalled",
            "回正后未能与找车前的路景对齐",
            state={"requested_degrees": side * degrees, "front_shift": shift},
        )
    if cruiser is not None:
        opposite = -1 if cruiser.center[0] >= 0.5 else 1
        shift = scenery_shift(before, pixels, opposite)
        if shift is not None and -side * shift >= min(0.025, degrees * 0.001):
            await _log(game, f"车身对侧路景横移 {shift:+.1%}，已确认镜头转动")
            return after
    await safe_abort(
        game,
        "overworld_v2_camera_stalled",
        f"{degrees:.0f}° 扫视后未确认路景朝预期方向移动",
        state={"requested_degrees": side * degrees, "scenery_shift": shift, "fresh_samples": samples},
    )


async def stage_observe_stealth(game):
    """Scout during the remaining delay following the first star."""
    started = getattr(game, "police_star_at", None) or time.monotonic()
    road_at = getattr(game, "police_road_at", None) or started
    game.police_star_at = game.police_road_at = None
    game.police_search_side = None
    game.police_scout_lock = None
    frame = await game.frame(fresh=True)
    pixels = reference(frame)
    party = read_party_vitality(pixels)
    slot, name = pickup_member(game)
    direct = not uses_pickup_stealth(game)
    if (
        not (detect_wanted_state(pixels).active or (await _wanted_banner(game, pixels)).active)
        or party.active_slot != slot
    ):
        await safe_abort(game, "overworld_v2_stealth_precondition", f"路肩未确认{name}和通缉星")
    seen = None

    async def scout():
        nonlocal seen
        current = pixels
        captured_at = getattr(frame, "captured_at", time.monotonic())
        recent = deque(maxlen=3)
        while True:
            car = await asyncio.to_thread(find_cruiser, current, None, tuple(reversed(recent)))
            if car is not None:
                seen = car
                game.police_scout_lock = (car, current, captured_at)
                game.police_search_side = -1 if car.center[0] < 0.5 else 1
                if direct:
                    return
            elif seen is None:
                game.police_search_side = patrol_indicator_side(current) or game.police_search_side
            recent.append(current)
            await asyncio.sleep(0.12)
            sample = await game.frame(fresh=True)
            captured_at = getattr(sample, "captured_at", time.monotonic())
            current = reference(sample)

    observer = asyncio.create_task(scout())
    try:
        while (remaining := started + STAR_TO_STEALTH_SECONDS - time.monotonic()) > 0:
            done, _ = await asyncio.wait({observer}, timeout=remaining)
            if done:
                observer.result()
                if direct:
                    break
        if direct:
            game.police_g_at = None
        else:
            game.police_g_at = time.monotonic()
            await game.input.hold("g", 0.08)
        game.police_approach_hp = party.hp_fraction
    finally:
        observer.cancel()
        await asyncio.gather(observer, return_exceptions=True)
    if direct:
        await _log(game, f"{name}从路肩直接靠车，{'已看到警车' if seen else '开始沿路找车'}")
        return {
            "pickup_method": "direct",
            "g_count": 0,
            "search_camera": "third_person",
            "field_member": {"slot": slot, "name": name},
            "direct_approach_box": seen.bbox if seen else None,
        }
    elapsed = round(game.police_g_at - started, 3)
    await _log(
        game, f"确认一星后 {elapsed:.2f} 秒按 G，{'按 G 前见过警车，先复核原方向' if seen else '开始找车'}"
    )
    return {
        "g_count": 1,
        "search_camera": "third_person",
        "star_to_g_seconds": elapsed,
        "pre_g_box": seen.bbox if seen else None,
        "wait_seconds": round(game.police_g_at - road_at, 3),
    }


async def _launch_locked_cruiser(game, token, pressed_at, *, to_camp=False):
    """Give throttle as soon as the driver controls appear."""
    ctl = game.input
    deadline = time.monotonic() + 2.4
    while True:
        frame = await game.frame(fresh=True)
        pixels = reference(frame)
        if police_driver_meter(pixels) or positive_police_speed(pixels):
            break
        if time.monotonic() >= deadline:
            if (field_hud(pixels) and selected_drive_row(pixels)) or not police_driver_hud(
                await game.texts(DRIVE_HELP)
            ):
                return None
            break
        await asyncio.sleep(0.055)
    confirmed = time.monotonic()
    game.police_seated_at = confirmed
    game.police_seated_frame = frame
    if game.options.mode == BOARD:
        await ctl.release()
        await _brake_to_rest(game, "Space")
        evidence = await game.capture_evidence(f"police_{token}_boarded", frame=frame, required=True)
        return {
            "boarded": True,
            "evidence": evidence,
            "f_to_driver_seconds": round(confirmed - pressed_at, 3),
        }
    departure = None
    mode = None
    rolling = None
    if to_camp:
        game.police_first_gas_at = None
        for _ in range(5):
            launch_pixels = reference(await game.frame(fresh=True))
            pose = _roadside_pose(launch_pixels)
            if pose is not None:
                break
            await asyncio.sleep(0.12)
        else:
            await _log(game, "已确认驾驶位，小地图暂缺车位或车头，停稳用地图核对起点")
            await _brake_to_rest(game, "Space")
            previous_phase = getattr(game, "gate_map_phase", None)
            game.gate_map_phase, game.gate_map_reads = "road", {}
            try:
                pose = await vehicle_map_fix(game)
            finally:
                game.gate_map_phase = previous_phase
            launch_pixels = reference(await game.frame(fresh=True))
        point, heading = pose
        mode = "west_road"
        game.gate_launch_anchor = launch_reference(launch_pixels, pose)
        await _log(game, f"已定位公路起点 {point}, 车头 {heading:.1f}°")
        departure = await launch_toward_west(game, pose)
        gas_at = game.police_first_gas_at
    else:
        gas_at = time.monotonic()
        await ctl.key_down("w")

    async def release_throttle():
        if not to_camp:
            try:
                await asyncio.sleep(0.9)
            finally:
                await ctl.key_up("w")

    released = asyncio.create_task(release_throttle())
    try:
        if gas_at is not None:
            latency = round(gas_at - pressed_at, 3)
            await _log(game, f"驾驶 HUD 已确认，F 到首次给油 {latency:.3f} 秒")
            until = time.monotonic() + (0.40 if to_camp else 1.6)
            while rolling is None and time.monotonic() < until:
                moving = await game.frame(fresh=True)
                if positive_police_speed(reference(moving)):
                    rolling = (time.monotonic(), moving)
                    break
                await asyncio.sleep(0.05)
        else:
            latency = None
            await _log(game, "已保留静止车位，进营段将核对路线后给油")
        evidence = await game.capture_evidence(f"police_{token}_boarded", frame=frame, required=True)
        speed_evidence = None
        if rolling:
            speed_evidence = await game.capture_evidence(
                f"police_{token}_moving", frame=rolling[1], required=True
            )
        return {
            "boarded": True,
            "evidence": evidence,
            "f_to_throttle": latency,
            "positive_speed_evidence": speed_evidence,
            "f_to_moving_seconds": round(rolling[0] - pressed_at, 3) if rolling else None,
            "f_to_driver_seconds": round(confirmed - pressed_at, 3),
            "departure_mode": mode,
            "reverse_seconds": (departure or {}).get("reverse_seconds", 0.0),
            "reverse": "s+a" if mode == "reverse_to_opening" else None,
            "seat_to_motion_seconds": round(rolling[0] - confirmed, 3) if rolling else None,
            "camp_departure": departure,
        }
    finally:
        await released


async def _walk_to_locked_door(ctl, moves, source):
    """Release each pulse on its own clock; cut it short when the selected door appears."""
    if source is None:
        for key, duration in moves:
            await ctl.hold(key, duration)
        return None

    async def walk():
        for key, duration in moves:
            try:
                await ctl.key_down(key)
                await asyncio.sleep(duration)
            finally:
                await ctl.key_up(key)

    motion = asyncio.create_task(walk())
    try:
        while True:
            sample = await source.capture()
            if sample is not None and (
                red_health_bar(sample.tile("health")) or selected_drive_tile(sample.tile("door"))
            ):
                return sample
            if motion.done():
                await motion
                return None
            await asyncio.wait({motion}, timeout=0.035)
    finally:
        if not motion.done():
            motion.cancel()
        await asyncio.gather(motion, return_exceptions=True)


def _along_road_key(before, after, road, reverse):
    from ..overworld.overworld_field import cone_bearing, cone_ring

    old, current = [cone_ring(minimap(px)) for px in (before, after)]
    heading = cone_bearing(current, np.minimum(old, current))
    if heading is None or road is None:
        return None
    target = road[0] + (180 if reverse else 0)
    keys = {"w": 0, "d": 90, "s": 180, "a": -90}
    error = {k: abs((heading + angle - target + 180) % 360 - 180) for k, angle in keys.items()}
    key = min(error, key=error.get)
    return key if error[key] <= 22 else None


async def stage_board_police_car(game, *, to_camp=False):
    game.police_vehicle_damage = None
    game.gate_large_impacts = []
    game.police_last_vehicle_hit = None
    game.police_seated_frame = None
    try:
        return await _approach_police_car(game, to_camp=to_camp)
    except TaskError as exc:
        if exc.code in {"account_in_use", "no_video"}:
            raise
        if exc.code == "overworld_v2_driver_danger":
            await _clear_driver_danger(game, exc)
            raise
        seated = game.police_seated_frame is not None
        if seated:
            exc.details["driver_evidence"] = await game.capture_evidence(
                f"police_seated_{time.time_ns()}", frame=game.police_seated_frame, required=True
            )
            await _log(game, f"已确认入座，进营起步失败，{exc.message}。释放按键并进入试用消星")
        elif not exc.code.startswith("overworld_v2_"):
            await _log(game, f"取车中断，{exc.message}")
            raise
        else:
            await _log(game, f"取车未完成，{exc.message}。释放按键，立即进试用消星")
        exc.details["boarding_stopped_at"] = time.monotonic()
        exc.details["scene"] = await game.capture_evidence(
            f"police_failure_{time.time_ns()}", fresh=False, required=True
        )
        try:
            last_frame = getattr(game, "current", None)
            on_wanted_road = last_frame is not None and detect_wanted_state(reference(last_frame)).active
            if seated:
                exc.details["recovery"] = await stage_clear_wanted_via_tutorial(game, from_driver=True)
            else:
                exc.details["recovery"] = await stage_clear_wanted_via_tutorial(
                    game, from_wanted_road=on_wanted_road
                )
            await _log(game, "已退出试用并确认零星")
        except TaskError as recovery_error:
            if recovery_error.code in {"account_in_use", "no_video"}:
                raise
            from .detention import detention_entry, leave_detention

            exc.details["recovery_error"] = recovery_error.message
            if await detention_entry(game):
                await _log(game, "已进入拘留所, 核对出狱设置")
                exc.details["detention"] = await leave_detention(game, teleport=True)
            else:
                await _log(game, f"试用消星未完成，{recovery_error.message}")
        raise
    finally:
        game.police_seated_frame = None


async def _approach_police_car(game, *, attempts=None, to_camp=False):
    ctl = game.input
    token = time.time_ns()
    last_car = previous = lock_evidence = None
    scout_lock = getattr(game, "police_scout_lock", None)
    body_reference = scout_lock
    game.police_scout_lock = None
    game.police_car_after_scan = None
    if scout_lock and time.monotonic() - scout_lock[2] <= 2.0:
        last_car, previous = scout_lock[:2]
    lost = unconfirmed_f = misses = tracked_frames = 0
    started = time.monotonic()
    last_car_seen_at = started
    last_detection_at = float("-inf")
    single_candidate = False
    last_slow_log = float("-inf")
    decisions = []
    milestones = {}
    game.police_boarding_times = milestones
    last_box = None
    next_frame = None
    near_lock = None
    near_since = float("-inf")
    last_scroll = 0
    skip_next_ocr = False
    near_steps = 0
    patrol_side = getattr(game, "police_search_side", None)
    game.police_search_side = None
    g_at = getattr(game, "police_g_at", None)
    game.police_g_at = None
    last_g_at = g_at or float("-inf")
    g_recasts = 0
    flank_key = None
    rear_flank = None
    scan_count = 0
    sweep_widths = 0.0
    first_sweep = True
    road_step = None
    previous_video = None
    sector_samples = []
    pending_motion = None
    pending_key = None
    previous_door = None
    motion_start = None
    since_lock_walk = 0.0
    stalled = 0
    stop_reason = "未能确认警车驾驶位"
    last_side = patrol_side or -1
    # G can hide a car behind a character effect. Keep the last sightline as a
    # search direction even when its box is too old for visual tracking.
    front_view = None
    front_step = 0
    front_side = last_side
    front_watch_until = 0.0
    first_walk = True
    close_steps = 0
    last_at_front = False
    low_cpu = getattr(game.ctx, "ocr_profile", "balanced") == "low_cpu"
    initial_hp = getattr(game, "police_approach_hp", None)
    pickup_slot = pickup_member(game)[0]
    stealth = uses_pickup_stealth(game)
    game.police_approach_hp = None
    minimum_hp = last_hp = initial_hp
    hp_samples = int(initial_hp is not None)
    low_after_damage = False
    health_frame = None
    choice_text = ()
    clipped_side = None
    source = None
    if game.use_door_tiles:
        from ...combat.combat_capture import VideoTileSource

        source = VideoTileSource(game, capture_key="__ntePoliceApproach")
        source.set_extra_regions({"door": DOOR_TILE, "health": TILES["health"][:4]}, include_combat=False)

    async def check_health(party, frame):
        nonlocal last_hp, initial_hp, minimum_hp, hp_samples, low_after_damage, health_frame
        number = getattr(frame, "video_frames", None)
        if number is not None and number == health_frame:
            return
        health_frame = number
        if party.active_slot != pickup_slot:
            low_after_damage = False
            return
        if party.hp_fraction is not None:
            last_hp = party.hp_fraction
            hp_samples += 1
            initial_hp = last_hp if initial_hp is None else initial_hp
            minimum_hp = min(last_hp if minimum_hp is None else minimum_hp, last_hp)
        if getattr(party, "red_hp", False):
            await safe_abort(
                game,
                "overworld_v2_boarding_damage",
                "当前操控角色血条已变红",
                state={
                    "slot": pickup_slot,
                    "initial_hp": initial_hp,
                    "hp": party.hp_fraction,
                    "red_hp": True,
                },
            )
        low = (
            party.hp_fraction is not None
            and party.hp_fraction <= 0.30
            and initial_hp is not None
            and initial_hp - party.hp_fraction >= 0.15
        )
        if low and low_after_damage:
            await safe_abort(
                game,
                "overworld_v2_boarding_damage",
                "取车角色掉血后连续处于低血量，停止靠车",
                state={"slot": pickup_slot, "initial_hp": initial_hp, "hp": party.hp_fraction},
            )
        low_after_damage = low

    async def enter(decision, frame, seen_at):
        nonlocal unconfirmed_f
        if hasattr(frame, "tile") and red_health_bar(frame.tile("health")):
            # The short walking pulse has already released its keys. Confirm whose
            # bar it is before abandoning the attempt or acting on the door prompt.
            frame = await game.frame(fresh=True)
            pixels = reference(frame)
            await check_health(read_party_vitality(pixels), frame)
            if not selected_drive_row(pixels):
                return None
            seen_at = time.monotonic()
        decision["input"] = "F"
        pressed_at = time.monotonic()
        decision["frame_to_f"] = round(pressed_at - seen_at, 4)
        if g_at is not None:
            decision["g_to_f_seconds"] = round(pressed_at - g_at, 3)
            observed = round(max(0.0, seen_at - g_at), 3)
            milestones.setdefault("g_to_drive_row_seconds", observed)
            if "g_to_beside_seconds" not in milestones:
                milestones.update(g_to_beside_seconds=observed, beside_source="驾驶交互范围")
        await game.press("f", settle=0)
        game.police_f_pressed_at = pressed_at
        await _log(
            game, f"警车驾驶行已选中，已按 F（识别到发键 {decision['frame_to_f']:.3f} 秒），等待驾驶 HUD"
        )
        result = await _launch_locked_cruiser(game, token, pressed_at, to_camp=to_camp)
        if hasattr(frame, "tile"):
            tile = frame.tile("door")
            ok, image = cv2.imencode(".png", tile)
            if not ok:
                raise TaskError("overworld_v2_evidence_failed", "无法保存驾驶选项画面")
            frame = GameFrame(tile, image.tobytes(), tile.shape[1], tile.shape[0], seen_at)
        decision["evidence"] = await game.capture_evidence(
            f"police_{token}_drive_row_{attempt}", frame=frame, required=True
        )
        if result:
            if g_at is not None:
                result.update(milestones)
                result["g_to_f_seconds"] = decision["g_to_f_seconds"]
                if result.get("f_to_moving_seconds") is not None:
                    result["g_to_moving_seconds"] = round(
                        pressed_at - g_at + result["f_to_moving_seconds"], 3
                    )
                result["g_to_driver_seconds"] = round(pressed_at - g_at + result["f_to_driver_seconds"], 3)
            return {
                **result,
                "police_lock": lock_evidence or decision["evidence"],
                "attempts": attempt,
                "unconfirmed_f_presses": unconfirmed_f,
                "knockbacks": unconfirmed_f,
                "lost_count": lost,
                "minimum_hp": minimum_hp,
                "g_recasts": g_recasts,
                "boarding_hp": {
                    "slot": pickup_slot,
                    "initial": initial_hp,
                    "last": last_hp,
                    "samples": hp_samples,
                },
                "door_seconds": round(
                    pressed_at
                    - started
                    + (result.get("f_to_throttle") or result.get("f_to_driver_seconds", 0)),
                    2,
                ),
                "decisions": decisions,
            }
        unconfirmed_f += 1  # Legacy receipts call this count "knockbacks".
        await _log(game, "已发 F，仍未确认驾驶 HUD，继续沿同一辆警车找门")
        return None

    try:
        for attempt in count(1) if attempts is None else attempts:
            scanned_car = game.police_car_after_scan if next_frame is not None else None
            game.police_car_after_scan = None
            read_started = time.monotonic()
            frame = next_frame if next_frame is not None else await game.frame(fresh=True)
            next_frame = None
            pixels = reference(frame)
            observed_at = time.monotonic()
            elapsed = observed_at - started
            if elapsed >= POLICE_BOARDING_LIMIT_SECONDS:
                stop_reason = f"取车用时超过 {POLICE_BOARDING_LIMIT_SECONDS:.0f} 秒，仍未确认驾驶位"
                break
            video = getattr(frame, "video_frames", None)
            if video is not None and video == previous_video:
                await asyncio.sleep(0.05)
                continue
            previous_video = video
            party = read_party_vitality(pixels)
            await check_health(party, frame)
            driver_ready = selected_drive_row(pixels)
            if driver_ready:
                decision = {"seconds": round(elapsed, 2), "selected_drive": True, "box": last_box}
                decisions.append(decision)
                result = await enter(decision, frame, started + elapsed)
                if result:
                    return result
                continue
            detection_started = time.monotonic()
            car = scanned_car
            local_track = False
            if (
                car is None
                and source is not None
                and last_car is not None
                and previous is not None
                and tracked_frames < 2
            ):
                car = track_cruiser(previous, pixels, last_car)
                local_track = car is not None
            # Reuse only an unambiguous lock between full detections. Any local
            # change in the road (including a car entering in front) forces YOLO now.
            if (
                low_cpu
                and local_track
                and single_candidate
                and observed_at - last_detection_at < 1.0
                and not interaction_bar_visible(pixels)
                and not road_view_changed(previous, pixels)
            ):
                candidates = [car]
            else:
                candidates = vehicle_candidates(pixels)
                single_candidate = len(candidates) == 1
                last_detection_at = observed_at
                if low_cpu and local_track and candidates:
                    car = None
                    local_track = False
            recent_body = (
                body_reference is not None
                and observed_at - body_reference[2] <= POLICE_BODY_REFERENCE_SECONDS
            )
            body_match = None
            if car is None and recent_body and last_box is None and front_step == 0 and candidates:
                car = match_scouted_body(body_reference[1], body_reference[0], pixels, candidates)
                if car is not None:
                    body_match = "scout"
                    await _log(game, "已在当前画面对上刚才警车的两侧车身，直接靠车")
            if car is None:
                car = find_cruiser(pixels, candidates)
            sector_done = False
            if car is None and sector_samples:
                for old in reversed(sector_samples):
                    car = flashing_roof_vehicle(old, pixels, candidates)
                    if car is not None:
                        break
                front_search = scout_lock is not None or last_box is not None
                sector_done = len(sector_samples) >= 3 or (not candidates and not front_search)
            if car is None and recent_body and last_box is not None:
                anchor, anchor_pixels, _ = body_reference
                if candidates:
                    car = match_scouted_body(anchor_pixels, anchor, pixels, candidates)
                else:
                    car = recover_unboxed_body(anchor_pixels, anchor, pixels)
                if car is not None:
                    body_match = "candidate_flanks" if candidates else "visible_flanks"
                    if misses:
                        await _log(game, "已用最近确认的两侧车身找回当前车位，继续靠门")
            if car is not None and not local_track and body_match is None:
                # Keep this independently identified frame across short tracking losses.
                # A template match must not prolong the lifetime of its own reference.
                body_reference = (car, pixels, getattr(frame, "captured_at", observed_at))
            detection_seconds = time.monotonic() - detection_started
            frame_seconds = observed_at - read_started
            if max(detection_seconds, frame_seconds) >= 0.5 and observed_at - last_slow_log >= 10:
                await _log(
                    game,
                    f"找车采样较慢，本轮取帧及画面准备 {frame_seconds:.2f} 秒，"
                    f"车辆识别 {detection_seconds:.2f} 秒，车辆候选 {len(candidates)} 个",
                )
                last_slow_log = observed_at
            if car is not None:
                last_car_seen_at = observed_at
            elif observed_at - last_car_seen_at >= POLICE_NO_CAR_SECONDS:
                stop_reason = f"连续 {POLICE_NO_CAR_SECONDS:.0f} 秒未确认可接近的警车"
                break
            if party.is_wiped:
                await safe_abort(
                    game,
                    "overworld_v2_party_wiped",
                    "取车时已确认全队倒下",
                    state={
                        "hp": minimum_hp,
                        "slot": party.active_slot,
                        "decisions": decisions,
                        "knockbacks": unconfirmed_f,
                    },
                )
            if car is None and party.active_slot not in (None, pickup_slot) and not field_hud(pixels):
                await ctl.release()
                from .detention import detention_entry

                if await detention_entry(game):
                    await safe_abort(game, "overworld_v2_detention", "取车时已确认拘留画面")
                continue
            fresh_identity = car is not None and not local_track
            if local_track:
                tracked_frames += 1
            elif car is not None:
                tracked_frames = 0
            elif last_car is not None and previous is not None and tracked_frames < 3:
                if source is None or tracked_frames >= 2:
                    car = track_cruiser(previous, pixels, last_car)
                if car is None and last_box is not None:
                    car = nearby_vehicle(pixels, last_car, candidates)
                tracked_frames += 1
            if car is not None:
                if fresh_identity and g_at is not None:
                    milestones.setdefault("g_to_lock_seconds", round(started + elapsed - g_at, 3))
                last_box = car.bbox
                if lock_evidence is None:
                    lock_evidence = await game.capture_evidence(
                        f"police_{token}_lock", frame=frame, required=True
                    )
                    await _log(game, f"已识别警车，车框 {car.bbox}")
                if fresh_identity and car.area_fraction >= 0.025:
                    near_lock, near_since = car, elapsed
                    since_lock_walk = 0.0
            # At the door, the body can clip outside the camera. A continuous drive prompt
            # survives a missed vehicle box while the character is standing next to the locked cruiser.
            identity = (
                car
                if car is not None and car.area_fraction >= 0.018
                else (near_lock if elapsed - near_since <= 9 and since_lock_walk <= 1.0 else None)
            )
            own = bike_offset(pixels)
            at_bike = own is not None and max(map(abs, own)) <= 3.5
            if identity is not None:
                # A second close car makes a single interaction row ambiguous.
                rivals = [
                    v
                    for v in candidates
                    if v.area_fraction >= 0.025
                    and abs(v.center[0] - identity.center[0]) > (v.bbox[2] + identity.bbox[2]) * 0.40
                ]
                if rivals or at_bike:
                    near_lock = identity = None
                    near_since = float("-inf")
            read_options = identity is not None and (
                source is None or (attempt % 3 == 0 and interaction_bar_visible(pixels))
            )
            if low_cpu:
                if read_options and attempt - last_scroll >= 2:
                    direction = drive_scroll_direction(pixels)
                    if direction is not None:
                        await game.wheel(direction)
                        last_scroll = attempt
                        continue
                if skip_next_ocr or (car is not None and car.area_fraction < 0.065 and near_steps < 3):
                    read_options = False
                skip_next_ocr = False
            hits = await game.texts(INTERACT_ROI) if read_options else []
            choice = filter_drive_interaction(hits)
            drive_ready = not at_bike and _drive_choice_ready(hits, choice, car=identity)
            if low_cpu and read_options and time.monotonic() - observed_at >= 0.5 and not drive_ready:
                # An officer or a new vehicle may have arrived during OCR. Recheck
                # the live scene and allow one visual-only decision before trying it again.
                skip_next_ocr = True
                continue
            choice_text = choice.texts
            decision = {
                "seconds": round(elapsed, 2),
                "box": car.bbox if car else None,
                "interactions": choice_text,
                "selected_drive": False,
                "near_own_vehicle": at_bike,
            }
            decisions.append(decision)
            if body_match:
                decision["body_match"] = body_match
            if drive_ready:
                # OCR can finish after the officer has taken the F slot.
                frame = await game.frame(fresh=True)
                fresh_pixels = reference(frame)
                await check_health(read_party_vitality(fresh_pixels), frame)
                decision["selected_drive"] = selected_drive_row(fresh_pixels)
                if not decision["selected_drive"]:
                    last_hits = await game.texts(INTERACT_ROI)
                    if not _drive_choice_ready(
                        last_hits, filter_drive_interaction(last_hits), car=identity
                    ):
                        continue
                    if low_cpu:
                        # The OCR fallback must still describe the current menu. A changed
                        # menu after a slow second read goes back through vehicle detection.
                        latest = await game.frame(fresh=True)
                        latest_pixels = reference(latest)
                        await check_health(read_party_vitality(latest_pixels), latest)
                        x, y, w, h = DOOR_TILE
                        if not np.array_equal(
                            fresh_pixels[y : y + h, x : x + w], latest_pixels[y : y + h, x : x + w]
                        ):
                            if not selected_drive_row(latest_pixels):
                                skip_next_ocr = True
                                continue
                        frame = latest
                result = await enter(decision, frame, started + elapsed)
                if result:
                    return result
                continue
            if (
                stealth
                and party.active_slot == pickup_slot
                and time.monotonic() - last_g_at >= 2
                and stealth_ready(pixels)
            ):
                await ctl.hold("g", 0.08)
                last_g_at = time.monotonic()
                g_recasts += 1
                decision["g_recast"] = True
                await _log(game, "G 隐身图标已就绪，已补按 G")
            wheel_car = (
                car if car is not None else (body_reference[0] if recent_body and last_box else None)
            )
            door = front_door_landmark(pixels, car) if car is not None else None
            move = None
            if (
                wheel_car is not None
                and close_steps < 3
                and not at_bike
                and not (door and door.get("feature") == "front_window_and_door")
                and sum(c.area_fraction >= 0.025 for c in candidates) <= 1
                and (
                    not candidates
                    or car is not None
                    or nearby_vehicle(pixels, wheel_car, candidates) is not None
                )
            ):
                side = close_front_fender_side(pixels, wheel_car)
                if side:
                    move = (side, 0.20)
                    decision["front_fender"] = side
                    await _log(game, f"已贴近车头，按 {side.upper()} 0.20 秒靠向前门")
                elif beside_rear_wheel(pixels, wheel_car):
                    move = ("w", 0.24)
                    decision["rear_wheel_step"] = close_steps + 1
                    await _log(game, "已在后轮旁，沿车身按 W 0.24 秒靠近前门")
            if move is not None:
                close_steps += 1
                last_at_front = move[0] != "w"
                if car is not None:
                    last_car, previous = car, pixels
                pending_motion = previous_door = None
                sector_samples.clear()
                misses = stalled = 0
                front_step = 0
                front_view = road_step = None
                decision["moves"] = [move]
                since_lock_walk += move[1]
                first_walk = False
                sample = await _walk_to_locked_door(ctl, [move], source)
                if sample is not None:
                    decision.update(selected_drive=True, during_approach=True)
                    result = await enter(decision, sample, sample.captured_at)
                    if result:
                        return result
                continue
            if car is None:
                pending_motion = None
                rear_flank = None
                stalled = 0
                if last_car is not None and misses == 0:
                    lost += 1
                misses += 1
                near_steps = 0
                if (
                    misses <= 2
                    and not last_at_front
                    and last_car is not None
                    and elapsed - near_since < 4
                    and identity is not None
                    and not at_bike
                ):
                    offset = last_car.center[0] - 0.5
                    if last_car.area_fraction >= 0.025:
                        last_target = previous_door["x"] - 0.5 if previous_door else offset
                        move = (
                            ("a" if last_target < 0 else "d", 0.20)
                            if misses == 1 and abs(last_target) > 0.18
                            else ("w", 0.36)
                        )
                        if clipped_side:
                            # At the front wheel a forward step takes us beyond the hood.
                            move = ("s", 0.18) if misses == 1 else (clipped_side, 0.16)
                        since_lock_walk += move[1]
                        sector_samples.clear()
                        decision["moves"] = [move]
                        sample = await _walk_to_locked_door(ctl, [move], source)
                        if sample is not None:
                            result = await enter(decision, sample, sample.captured_at)
                            if result:
                                return result
                        else:
                            await _log(game, f"车框暂失，沿最近车身移动 {move[0].upper()} {move[1]:.2f} 秒")
                        continue
                if misses > 1:
                    last_car = previous = None
                if road_step is not None:
                    key, baseline = road_step
                    road_step = None
                    section = road_cross_section(pixels)
                    if section and abs(section[1] - baseline) < 2.5 and abs(section[1]) < section[2] + 3:
                        await ctl.hold(key, 0.22)
                        decision["road_search"] = key
                        decision["moves"] = [(key, 0.22)]
                        sector_samples.clear()
                        await _log(game, f"沿当前路肩 {key.upper()} 0.22 秒，松键重新找车")
                        continue
                if not sector_done:
                    sector_samples.append(pixels)
                    await asyncio.sleep(0.12)
                    continue
                if front_step == 4:
                    if observed_at < front_watch_until:
                        sector_samples = (sector_samples + [pixels])[-3:]
                        await asyncio.sleep(0.15)
                        continue
                    # A stale scout sighting must not confine the rest of the
                    # attempt to the forward sector or authorize a door press.
                    scout_lock = body_reference = last_car = previous = None
                    last_box = near_lock = lock_evidence = previous_door = clipped_side = None
                    near_since = float("-inf")
                    front_step = tracked_frames = close_steps = 0
                    front_view = flank_key = None
                    last_at_front = False
                    first_walk = True
                    decision["lost_front"] = True
                    await _log(game, "正面和两侧复核未见警车，已清除旧车框，继续原地转向后方找车")
                if scout_lock is not None or last_box is not None:
                    if front_step == 0:
                        front_view = pixels
                        front_side = last_side if last_box else (-1 if scout_lock[0].center[0] < 0.5 else 1)
                    side = (front_side, -front_side, -front_side, front_side)[front_step]
                    returning = front_step in (1, 3)
                    front_step += 1
                    decision.update(turn=side * 15, return_to_front=returning)
                    await _log(game, "向原先正面回看" if returning else "原地小幅扫视 15°，复核刚才的警车")
                    next_frame = await _scan_road_sector(
                        game,
                        pixels,
                        side,
                        15,
                        check_health=check_health,
                        return_view=front_view if returning else None,
                    )
                    if front_step == 4 and last_box is not None:
                        front_watch_until = time.monotonic() + 2.0
                        await _log(game, "已回到正面，原地复核新车框和车门交互")
                    sector_samples.clear()
                    continue
                if scan_count == 0:
                    last_side = patrol_indicator_side(pixels) or last_side
                elif scan_count >= SWEEP_MAX_TURNS or (
                    scan_count >= 10 and sweep_widths >= SWEEP_MIN_WIDTHS
                ):
                    last_side *= -1
                    scan_count = 0
                    sweep_widths = 0.0
                    first_sweep = False
                    await _log(game, "当前方向未见警车，换方向沿路查找")
                decision.update(turn=last_side * 45, lost=misses)
                # A camera-only turn clears the visual tracker but preserves proximity.
                last_car = previous = None
                next_frame = await _scan_road_sector(game, pixels, last_side, 45, check_health=check_health)
                # Inspect this exact frame before another turn, including a car
                # that was only visible briefly at the edge of the screen.
                sector_samples.clear()
                turned = reference(next_frame)
                shift = scenery_shift(pixels, turned)
                if shift is not None:
                    sweep_widths += max(0.0, -last_side * shift)
                scan_count += 1
                decision.update(scan=scan_count, scenery_shift=shift, sweep_widths=round(sweep_widths, 3))
                if not first_sweep:
                    section = road_cross_section(turned)
                    key = _along_road_key(pixels, turned, section, (scan_count // 3) % 2)
                    road_step = (key, section[1]) if key else None
                continue
            misses = 0
            front_step = 0
            front_view = None
            road_step = None
            sector_samples.clear()
            scan_count = 0
            sweep_widths = 0.0
            first_sweep = True
            last_car, previous = car, pixels
            offset = car.center[0] - 0.5
            walk_after_scan = scanned_car is not None
            if door is not None:
                last_at_front = False
            x, y, width, height = car.bbox
            clipped_side = None
            if identity is not None and door is None and height >= 0.45 and y + height >= 0.78:
                if x >= 0.42 and x + width >= 0.92:
                    clipped_side = "d"
                elif x <= 0.08 and x + width <= 0.58:
                    clipped_side = "a"
            if door is not None:
                offset = door["x"] - 0.5
                decision["front_door"] = door
                await _log(
                    game,
                    f"车头朝{'左' if door['nose'] == 'left' else '右'}，前门目标位于屏宽 {door['x']:.0%}",
                )
            rear_move = None
            if (
                door is None
                and identity is not None
                and car.area_fraction >= 0.065
                and rear_plate_visible(pixels, car)
            ):
                left, top, width, height = car.bbox
                right = left + width
                if top + height >= 0.69:
                    # Direct pickup needs room past the bumper before W can reach the front door.
                    inset = 0.14 if stealth else 0.025
                    if left + inset < 0.5 < right - inset:
                        rear_move = ("a" if 0.5 - left < right - 0.5 else "d", 0.24)
                    elif min(abs(0.5 - left), abs(0.5 - right)) <= 0.14:
                        rear_move = ("w", 0.62 if not stealth and source is not None else 0.24)
            if not stealth:
                if rear_move and rear_move[0] == "w":
                    rear_flank = ("d" if car.center[0] > 0.5 else "a", elapsed)
                elif (
                    clipped_side
                    and rear_flank
                    and clipped_side == rear_flank[0]
                    and elapsed - rear_flank[1] <= 2.2
                    and rear_move is None
                ):
                    # The near rear wheel can fill the frame and hide the plate.
                    # Continue alongside the same side until the front door appears.
                    rear_move = ("w", 0.44)
                    decision["following_rear_wheel"] = True
                else:
                    rear_flank = None
            passed_car = False
            if pending_motion is not None:
                dx = car.center[0] - pending_motion.center[0]
                growth = car.area_fraction / pending_motion.area_fraction - 1
                decision.update(box_dx=round(dx, 3), area_change=round(growth, 3))
                await _log(game, f"移动后车框横移 {dx:+.1%} 屏宽，面积变化 {growth:+.0%}")
                static_box = abs(dx) < 0.015 and abs(growth) < 0.08
                if static_box and motion_start is not None:
                    from .motion import walking_expansion

                    expansion = walking_expansion(motion_start, pixels)
                    decision["scenery_expansion"] = expansion
                    if expansion is not None and abs(expansion) >= 0.004:
                        static_box = False
                stalled = stalled + 1 if static_box else 0
                passed_car = growth < -0.20 and abs(dx) > 0.09 and abs(offset) > 0.12
                pending_motion = None
                if (
                    previous_door
                    and door
                    and pending_key in ("a", "d")
                    and previous_door["nose"] == door["nose"]
                ):
                    door_dx = door["x"] - previous_door["x"]
                    decision["door_dx"] = round(door_dx, 3)
                    wrong_way = door_dx < -0.035 if pending_key == "a" else door_dx > 0.035
                    if (
                        not walk_after_scan
                        and rear_move is None
                        and wrong_way
                        and abs(offset) > 0.06
                        and abs(offset) > abs(previous_door["x"] - 0.5) + 0.025
                    ):
                        last_side = 1 if offset > 0 else -1
                        decision["turn"] = last_side * min(30, abs(offset) * 76)
                        next_frame = await _scan_road_sector(
                            game,
                            pixels,
                            last_side,
                            abs(decision["turn"]),
                            cruiser=car,
                            check_health=check_health,
                        )
                        continue
            if abs(offset) > 0.05:
                last_side = 1 if offset > 0 else -1
            if (
                not walk_after_scan
                and not clipped_side
                and rear_move is None
                and passed_car
                and abs(offset) > 0.26
            ):
                decision["turn"] = last_side * min(30, abs(offset) * 76)
                next_frame = await _scan_road_sector(
                    game, pixels, last_side, abs(decision["turn"]), cruiser=car, check_health=check_health
                )
                continue
            if choice.drive_hit and attempt - last_scroll >= 2:
                selected_key = next(
                    (h for h in hits if normalized_text(h.text).lower() == "f" and h.score >= 0.7), None
                )
                selected_y = selected_key.y if selected_key else highlighted_interaction_y(pixels, hits)
                if selected_y is not None and abs(selected_y - choice.drive_hit.y) > 0.02:
                    direction = 120 if choice.drive_hit.y > selected_y else -120
                    await game.wheel(direction)
                    last_scroll = attempt
                    decision["scroll"] = direction
                    await asyncio.sleep(0.15)
                    continue
            side_visible = door is not None or width * pixels.shape[1] > height * pixels.shape[0] * 1.60
            if side_visible and car.area_fraction >= 0.07 and y + height >= 0.68 and g_at is not None:
                milestones.setdefault("g_to_side_visible_seconds", round(started + elapsed - g_at, 3))
            if (
                side_visible
                and car.area_fraction >= 0.09
                and y + height >= 0.82
                and abs(offset) <= 0.15
                and g_at is not None
            ):
                milestones.setdefault("g_to_beside_seconds", round(started + elapsed - g_at, 3))
                milestones.setdefault("beside_source", "车侧画面估计")
            # With the front flank still visible, step towards its door. A pan
            # here lost the cruiser when its rear crossed the right screen edge.
            near_screen_edge = (
                side_visible
                and car.area_fraction >= 0.075
                and y + height >= 0.69
                and (x <= 0.035 or x + width >= 0.965)
            )
            if (
                not walk_after_scan
                and not clipped_side
                and not near_screen_edge
                and rear_move is None
                and abs(offset) > (0.29 if car.area_fraction >= 0.04 else 0.16)
            ):
                decision["turn"] = last_side * min(30, abs(offset) * 76)
                next_frame = await _scan_road_sector(
                    game, pixels, last_side, abs(decision["turn"]), cruiser=car, check_health=check_health
                )
                continue
            if stalled >= 2:
                # Back clear of the body before changing the approach angle.
                stalled = 0
                rear_flank = None
                if rear_move is None and (clipped_side or last_at_front):
                    side = clipped_side or ("a" if offset < 0 else "d")
                    moves = [("s", 0.40), (side, 0.48)]
                    last_at_front = True
                    decision["around_blocked_bumper"] = side
                elif rear_move and not stealth:
                    side = "d" if car.center[0] < 0.5 else "a"
                    moves = [("s", 0.25), (side, 0.40), ("w", 0.62)]
                    decision["rear_escape"] = side
                else:
                    side = "d" if offset > 0 else "a"
                    moves = [("s", 0.32), (side, 0.20), ("w", 0.24)]
                await _log(
                    game, f"车框连续变化小，退开后向{'右' if side == 'd' else '左'}绕一步，再靠近车门"
                )
            elif rear_move:
                moves = [rear_move]
                decision["rear_corner"] = True
            elif clipped_side:
                moves = [(clipped_side, 0.16)]
                decision["clipped_side"] = clipped_side
            elif (
                door is None
                and identity is not None
                and car.area_fraction >= 0.085
                and y + height >= 0.76
                and width * pixels.shape[1] <= 1.9 * height * pixels.shape[0]
                and x + 0.15 * width < 0.5 < x + 0.85 * width
            ):
                # A close end-on body blocks the player. Go around its nearest edge.
                side = "a" if car.center[0] >= 0.5 else "d"
                moves = [(side, 0.22)]
                last_at_front = True
                decision["around_vehicle_end"] = side
            elif (
                not side_visible and y + height < 0.80 and car.area_fraction >= 0.025 and abs(offset) > 0.14
            ):
                moves = [("a" if offset < 0 else "d", 0.22), ("w", 0.36)]
            elif not side_visible and abs(offset) <= 0.14 and y + height < 0.80:
                moves = [("w", 0.45)]
            elif not side_visible and (abs(x - 0.5) < 0.06 or abs(x + width - 0.5) < 0.06):
                # Already level with one edge of the bumper. Move past it along the flank.
                moves = [("w", 0.45)]
            elif not side_visible:
                # Round the nearest bumper corner and inspect the new aspect before advancing.
                if flank_key is None:
                    flank_key = "a" if car.center[0] >= 0.5 else "d"
                moves = [(flank_key, 0.24)]
            elif (
                door
                and car.area_fraction >= 0.09
                and y + height >= 0.72
                and (
                    (door["nose"] == "right" and offset < -0.055)
                    or (door["nose"] == "left" and offset > 0.055)
                )
            ):
                # Beside the hood: slide back towards the front door before walking into the car.
                moves = [("a" if offset < 0 else "d", 0.20)]
                decision["hood_to_door"] = True
            elif abs(offset) > 0.145:
                moves = [("a" if offset < 0 else "d", 0.24)]
            elif car.area_fraction < 0.09 or y + height < 0.82 or near_steps == 0:
                moves = [("w", 0.55 if y + height < 0.76 or car.area_fraction < 0.07 else 0.4)]
            else:
                if door is not None:
                    flank_key = "a" if door["x"] < 0.5 else "d"
                elif flank_key is None:
                    flank_key = "a" if offset <= 0 else "d"
                if near_steps % 5 == 0 and door is None:
                    flank_key = "d" if flank_key == "a" else "a"
                moves = [("w", 0.19)] if near_steps % 3 == 0 else [(flank_key, 0.24)]
                decision["flank"] = flank_key
            near_steps += 1
            decision["moves"] = moves
            since_lock_walk += sum(duration for _, duration in moves)
            sample = await _walk_to_locked_door(ctl, moves, source)
            if sample is not None:
                decision["selected_drive"] = True
                decision["during_approach"] = True
                result = await enter(decision, sample, sample.captured_at)
                if result:
                    return result
            else:
                pending_motion = car
                pending_key = moves[-1][0]
                previous_door = door
                motion_start = pixels
                executed = "、".join(f"{key.upper()} {duration:.2f} 秒" for key, duration in moves)
                action = (
                    "从后轮沿车侧走向前门"
                    if decision.get("rear_corner")
                    else ("沿车身找门" if "flank" in decision else "靠车")
                )
                prefix = "首次靠车，" if first_walk else ""
                await _log(game, f"{prefix}{action}已执行 {executed} 并松键，正在核对新画面")
                first_walk = False
            await asyncio.sleep(0.10)
        heading = _minimap_heading_deg(pixels)
        await safe_abort(
            game,
            "overworld_v2_boarding_failed",
            stop_reason,
            state={
                "heading": heading,
                "last_box": last_box,
                "interactions": choice_text,
                "minimum_hp": minimum_hp,
                "lost_count": lost,
                "police_lock": lock_evidence,
                "knockbacks": unconfirmed_f,
                "g_recasts": g_recasts,
                "decisions": decisions,
            },
        )
    finally:
        await ctl.release()
        if source is not None:
            await source.close()


async def stealth_and_board(game, *, to_camp=False):
    stealth = await stage_observe_stealth(game)
    boarded = await stage_board_police_car(game, to_camp=to_camp)
    return {**stealth, **boarded}


async def pickup_with_retries(game, attempt, limit, save_failure):
    for number in range(1, limit + 2):
        try:
            return await attempt()
        except TaskError as error:
            if (
                error.code
                not in {
                    "overworld_v2_boarding_failed",
                    "overworld_v2_boarding_damage",
                    "overworld_v2_camera_stalled",
                    "overworld_v2_detention",
                    "overworld_v2_return_road_missing",
                }
                or "driver_evidence" in error.details
            ):
                raise
            recovery = error.details.get("recovery") or {}
            detention = error.details.get("detention") or {}
            cleared = recovery.get("wanted_cleared") is True or (
                detention.get("released") is True and detention.get("phone") == "active"
            )
            await save_failure(
                {
                    "attempt": number,
                    "code": error.code,
                    "message": error.message,
                    "scene": error.details.get("scene") or error.details.get("evidence"),
                    "zero_star_evidence": recovery.get("zero_star_evidence"),
                    "detention": detention or None,
                    "cleared": cleared,
                }
            )
            if number > limit or not cleared:
                raise
            await game.input.release()
            await _log(game, f"取车失败，重新从南侧电话亭取车，第 {number}/{limit} 次重试")


async def patrol_camp(game, settings, gate, current_round, on_checkpoint):
    """Drive the demonstrated circuit only after checking the stopped gate pose."""
    legs = build_demo_route()
    patrol_count = len(legs)
    current_round.update(total_legs=patrol_count, visited_legs=[], patrol_photos=[], stuck_recoveries=0)
    await _log(game, "已确认警车抵达南门, 开始沿营内路线连续驾驶")
    patrol_started = time.monotonic()
    patrol_maps_at_start = getattr(game, "vehicle_map_opens", 0)
    game.patrol_last_map_recovery = None
    game.patrol_odometry_distance = 0.0
    game.patrol_map_relocalizations = 0
    game.patrol_local_checkpoints = 0
    game.patrol_start_fix = None
    if gate.get("heading") is not None:
        await set_patrol_reference(game, tuple(gate["gate"]), gate["heading"])
        game.patrol_start_fix = (tuple(gate["gate"]), gate["heading"])

    photos = []
    route_size = len(legs)
    leg_started = patrol_started
    maps_at_leg_start = 0

    async def on_leg_done(result: CruiseResult) -> None:
        nonlocal leg_started, maps_at_leg_start
        reached = time.monotonic()
        leg_seconds = round(reached - leg_started, 1)
        map_checks = game.patrol_map_relocalizations - maps_at_leg_start
        if result.leg_index <= patrol_count:
            photo = await game.capture_evidence(
                f"police_patrol_{result.leg_index:02d}_{time.time_ns()}", fresh=True
            )
            photos.append(
                {
                    "leg": result.to_name,
                    "file": photo,
                    "position": list(result.position),
                    "reached_utc_epoch": time.time() - (time.monotonic() - reached),
                    "elapsed_seconds": round(reached - patrol_started, 1),
                    "leg_seconds": leg_seconds,
                    "map_relocalizations": map_checks,
                }
            )
            if current_round is not None:
                current_round["patrol_photos"] = list(photos)
        label = f"{result.from_name}->{result.to_name}"
        if current_round is not None:
            if label not in current_round["visited_legs"]:
                current_round["visited_legs"].append(label)
            current_round["stuck_recoveries"] = (
                current_round.get("stuck_recoveries", 0) + result.stuck_recoveries
            )
            current_round["position"] = list(result.position)
        if on_checkpoint is not None:
            on_checkpoint(label)
        await _log(
            game,
            f"巡场 {result.leg_index}/{route_size} 已到{result.to_name}，用时 {leg_seconds:.1f} 秒，"
            f"驾驶操作 {result.pulses} 次，途中大地图复核 {map_checks} 次",
        )
        leg_started = time.monotonic()
        maps_at_leg_start = game.patrol_map_relocalizations

    legs[0] = replace(legs[0], points=(tuple(gate["gate"]), *legs[0].points[1:]))
    results = await cruise_circuit(
        game,
        legs,
        max_stuck_retries=settings.max_stuck_retries,
        on_leg_done=on_leg_done,
        initial_heading=gate.get("heading"),
        first_waypoint=1,
        start_position=tuple(gate["gate"]),
    )
    await _brake_to_rest(game, "Space")
    parked = await game.capture_evidence(f"police_patrol_end_{time.time_ns()}", fresh=True, required=True)
    if len(results) != patrol_count or not all(leg.completed for leg in results):
        await safe_abort(game, "route_incomplete", "巡场段数不完整, 未记为完成")
    if results[-1].stopped_map_verified:
        final_position, final_heading = results[-1].position, results[-1].heading
    else:
        final_position, final_heading = await vehicle_map_fix(game)
    if distance(final_position, legs[-1].end) > 0.018:
        await safe_abort(
            game,
            "overworld_v2_patrol_end_unconfirmed",
            "大地图未确认警车停在指定巡点",
            leg=legs[-1],
            position=final_position,
            state={"speed": "zero"},
            capture_map=True,
        )
    final_pose = {
        "final_heading": final_heading,
        "peak_speed_kmh": getattr(game, "camp_peak_speed", None),
        "waits": getattr(game, "camp_waits", []),
        "ramp_detour": getattr(game, "camp_ramp_detour", None),
        "map_evidence": await game.capture_evidence(
            f"police_patrol_end_map_{time.time_ns()}", frame=game.last_parked_world_map[2], required=True
        ),
    }
    elapsed = time.monotonic() - patrol_started
    await _log(game, f"最后一个巡点已停车, 营内驾驶用时 {elapsed:.1f} 秒")
    final_pose["final_hold"] = await wait_at_central_parking(game, legs[-1], final_position)
    final_pose["waits"].append(final_pose["final_hold"])
    speed_samples: dict[str, int] = {}
    for leg in results:
        for band, samples in leg.speed_samples:
            speed_samples[band] = speed_samples.get(band, 0) + samples
    return {
        "gate": gate,
        "route_revision": DEMO_CIRCUIT_REVISION,
        **final_pose,
        "parked_evidence": parked,
        "bridges": [event for leg in results for event in leg.bridge_events],
        "patrol_photos": photos,
        "legs_completed": sum(result.leg_index <= patrol_count and result.completed for result in results),
        "patrol_seconds": round(elapsed, 1),
        "map_relocalizations": game.patrol_map_relocalizations,
        "patrol_world_map_opens": getattr(game, "vehicle_map_opens", 0) - patrol_maps_at_start,
        "local_checkpoint_calibrations": game.patrol_local_checkpoints,
        "speed_band_samples": speed_samples,
        "total_pulses": sum(r.pulses for r in results),
        "stuck_recoveries": sum(r.stuck_recoveries for r in results),
        "final_position": list(final_position),
    }


async def stage_clear_wanted_via_tutorial(game, *, from_driver=False, from_wanted_road=False) -> dict:
    """Stage 7: F1 `角色教学 -> 前往 -> Esc -> 确认退出`, verify HUD & 0 wanted stars."""
    await _log(game, "打开 F1 角色教学并退出，核对大世界 HUD 和零星")
    await game.input.release()
    if from_wanted_road or not await game.find("探索指南", F1_GUIDE_TITLE_ROI, contains=True, fresh=True):
        if not (from_driver or from_wanted_road):
            await game.ensure_map()
        await game.press("F1", settle=0.8)
        await game.wait_text("探索指南", F1_GUIDE_TITLE_ROI, contains=True, timeout=8)

    tab_hits = await game.texts(F1_TUTORIAL_TAB_ROI, fresh=True)
    role_tab = detect_tutorial_screen(tab_hits)["role_tab"]
    if role_tab is None:
        # The guide opens on the progress page; the fifth icon is 教学.
        await game.tap(0.055, 0.696, settle=0.5)
        tab_hits = await game.texts(F1_TUTORIAL_TAB_ROI, fresh=True)
        role_tab = detect_tutorial_screen(tab_hits)["role_tab"]
    if role_tab is not None:
        await game.tap(role_tab.x, role_tab.y, settle=0.6)
    else:
        await game.click_text("角色教学", F1_TUTORIAL_TAB_ROI, contains=True, timeout=6, settle=0.6)

    # Click first `前往` button in character tutorial list.
    list_hits = await game.texts(F1_TUTORIAL_LIST_ROI, fresh=True)
    go_button = detect_tutorial_screen(list_hits)["go_button"]
    if go_button is not None:
        await game.tap(go_button.x, go_button.y, settle=1.5)
    else:
        await game.click_text("前往", F1_TUTORIAL_LIST_ROI, timeout=8, settle=1.5)

    # On first visit an introduction card can block Escape throughout the trial.
    await asyncio.sleep(1.2)
    dialog = ExitDialog()
    card_clicked = False
    next_escape = 0
    for attempt in range(18):
        seen = await dialog.observe(game)
        if dialog.clicks:
            break
        if not seen:
            button = await tutorial_card(game)
            if button is not None:
                if not card_clicked:
                    await _log(game, "已确认角色教学说明页，点击右下角「确定」后再退出教学")
                    await game.tap(button.x, button.y, settle=0.8)
                    card_clicked = True
                    next_escape = attempt + 1
                    continue
            elif attempt >= next_escape:
                await game.press("Escape", settle=0.9)
                next_escape = attempt + 3
                continue
        await asyncio.sleep(0.6)
    if not dialog.clicks:
        raise TaskError("tutorial_exit_missing", "未确认角色教学的退出弹窗")
    await game.wait_map(timeout=90, exit_dialog=dialog)
    frame = await game.frame(fresh=True)
    pixels = reference(frame)
    banner_hits = await game.texts(WANTED_BANNER_ROI, fresh=False)
    wanted = detect_wanted_state(pixels, banner_hits)
    if wanted.active or wanted.stars != 0:
        await safe_abort(
            game,
            "overworld_v2_wanted_not_cleared",
            f"退出角色教学后仍检测到 {wanted.stars} 星通缉",
            evidence_label="overworld_v2_stars_remaining",
            state={"stars": wanted.stars, "cyan_ratio": wanted.cyan_ratio},
        )
    camp_pos = minimap_position(minimap(pixels))
    party = read_party_vitality(pixels)
    return {
        "stars": wanted.stars,
        "hud_restored": True,
        "wanted_cleared": True,
        "active_slot": party.active_slot,
        "hp_fraction": party.hp_fraction,
        "zero_star_evidence": await game.capture_evidence(
            f"police_zero_star_{time.time_ns()}", frame=frame, required=True
        ),
        "camp_position": list(camp_pos) if camp_pos is not None else None,
    }


async def _wanted_driver(game):
    pixels = reference(await game.frame(fresh=True))
    if not (
        stopped_police_meter(pixels)
        or police_driver_meter(pixels)
        or police_driver_hud(await game.texts(DRIVE_HELP, fresh=False))
    ):
        return False
    if detect_wanted_state(pixels).active or (await _wanted_banner(game, pixels)).active:
        return True
    return bool(await game.find("通缉状态", WANTED_BANNER_ROI, contains=True, fresh=True))


async def _clear_driver_danger(game, exc):
    if exc.details.get("recovery_attempted"):
        return
    exc.details["recovery_attempted"] = True
    try:
        exc.details["recovery"] = await stage_clear_wanted_via_tutorial(
            game, from_driver=True, from_wanted_road=True
        )
    except TaskError as recovery_error:
        exc.details["recovery_error"] = recovery_error.message
