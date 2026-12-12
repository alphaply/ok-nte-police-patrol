import asyncio
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from ...assets_io import read_image
from ...common.map_icons import (
    cancel_pin_editor,
    landmark_icon,
    selected_camp_icon,
    tap_landmark,
)
from ...common.visual import normalized_text
from ...errors import TaskError

PANEL = (0.722, 0.04, 0.27, 0.16)
BUTTON = (0.725, 0.835, 0.26, 0.105)
MAP_LABEL = (0.03, 0.84, 0.18, 0.15)
INTERACT = (0.57, 0.47, 0.27, 0.17)
DRIVE_HELP = (0.85, 0.49, 0.147, 0.405)


def reference(frame):
    pixels = frame.pixels
    if pixels.shape[:2] != (1080, 1920):
        pixels = cv2.resize(pixels, (1920, 1080))
    return pixels


@lru_cache(maxsize=12)
def template(name):
    path = Path(__file__).resolve().parents[2] / "assets" / f"overworld_{name}.png"
    result = read_image(str(path), cv2.IMREAD_GRAYSCALE)
    if result is None:
        raise TaskError("resource_missing", f"锄地识别素材缺失：{name}")
    return result


def locate(pixels, name, bounds, *, minimum=0.85):
    x1, y1, x2, y2 = bounds
    target = template(name)
    area = cv2.cvtColor(pixels[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    if name in {
        "low_roads",
        "mid_terrain",
        "south_gate_road",
        "center",
        "southwest",
        "southeast",
        "northwest",
    }:
        # The map draws custom pins much brighter than the terrain. Cap their
        # contrast at the brightest road tone before correlating road shapes.
        ceiling = int(np.percentile(target, 99))
        area = np.minimum(area, ceiling)
        target = np.minimum(target, ceiling)
    scores = cv2.matchTemplate(area, target, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < minimum:
        return None
    return (x1 + x + target.shape[1] / 2, y1 + y + target.shape[0] / 2)


def route_color(pixels):
    hsv = cv2.cvtColor(pixels, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (84, 145, 135), (102, 255, 255))


def north_booth(pixels):
    road = locate(pixels, "low_roads", (0, 65, 1880, 1030), minimum=0.79)
    if road is None:
        return None
    return road[0] - 85, road[1] + 118


def road_arrival(pixels):
    # At the verified parking spot the solid guide line gives way to the dashed
    # northbound footpath. The race flag lies west of the rider on the same road.
    mini = pixels[:230, :244]
    strip = route_color(mini)[63:126, 143:177]
    rows = np.any(strip > 0, axis=1)
    runs = np.count_nonzero(rows[1:] & ~rows[:-1])
    west = cv2.cvtColor(mini[97:167, 56:137], cv2.COLOR_BGR2HSV)
    flag = cv2.inRange(west, (145, 145, 140), (174, 255, 255))
    return runs >= 1 and rows.sum() > 9 and cv2.countNonZero(flag) > 22


async def alt_click(game, x, y):
    await game.input.key_down("Alt")
    try:
        await game.tap(x, y)
    finally:
        await game.input.key_up("Alt")


def map_zoom_controls(pixels):
    # The map has a dark plus and minus on two white circles on its left edge.
    gray = cv2.cvtColor(pixels[345:790, 76:116], cv2.COLOR_BGR2GRAY)
    for cy, plus in ((364, True), (772, False)):
        y, x = cy - 345, 20
        corners = [int(gray[y + dy, x + dx]) for dy in (-6, 6) for dx in (-6, 6)]
        background = min(corners)
        if background < 140 or background - int(gray[y - 1 : y + 2, x - 6 : x + 7].mean()) < 55:
            return False
        if plus != (background - int(gray[y - 6 : y - 3, x - 1 : x + 2].mean()) > 55):
            return False
    return True


async def open_map(game):
    await game.ensure_map()
    await game.press("m", settle=0.65)
    for _ in range(3):
        if map_zoom_controls(reference(await game.frame(fresh=True))):
            return
        await asyncio.sleep(0.2)
    if await game.find("都市闲趣", MAP_LABEL, contains=True, fresh=True):
        return
    if await game.map_ready():
        await game.press("m", settle=0.65)
        if map_zoom_controls(reference(await game.frame(fresh=True))):
            return
    await game.wait_text("都市闲趣", MAP_LABEL, contains=True, timeout=7)


def camp_map_marker(pixels):
    marker = locate(pixels, "mid_gate_mark", (85, 72, 1860, 1005), minimum=0.80)
    if marker is not None:
        return marker
    selected = selected_camp_icon(pixels[72:1005, 85:1860])
    if selected is not None:
        return selected[0] + 85, selected[1] + 72


def map_motion(before, after):
    """Compare roads and large map details, excluding the fixed map controls."""

    def roads(image):
        area = cv2.cvtColor(image[144:922, 220:1700], cv2.COLOR_BGR2GRAY)
        return cv2.resize(np.minimum(area, 84), (370, 195), interpolation=cv2.INTER_AREA)

    return float(np.mean(cv2.absdiff(roads(before), roads(after)) > 12))


async def find_north(game, *, booth):
    name = "南侧电话亭" if booth else "废弃演训场"
    kind = "phone" if booth else "camp"
    await game.tap(0.05, 0.670 if booth else 0.526)
    before = None
    unchanged = 0
    history = []
    for attempt in range(6):
        frame = await game.frame(fresh=True)
        pixels = reference(frame)
        if not map_zoom_controls(pixels):
            if await cancel_pin_editor(game):
                before = None
                continue
            if not await game.find("都市闲趣", MAP_LABEL, contains=True):
                raise TaskError("map_closed", f"查找{name}时未确认大地图，已停止拖动")
        hit = north_booth(pixels) if booth else camp_map_marker(pixels)
        if not booth and hit is None:
            terrain = locate(pixels, "mid_terrain", (65, 52, 1860, 1012), minimum=0.87)
            if terrain:
                hit = terrain[0] + 55, terrain[1] + 109
        if hit and 103 < hit[0] < 1820 and 75 < hit[1] < 985:
            icon = landmark_icon(pixels, hit, kind)
            if icon:
                await asyncio.sleep(0.15)
                fresh = reference(await game.frame(fresh=True))
                confirmed = landmark_icon(fresh, hit, kind)
                if confirmed and np.linalg.norm(np.subtract(icon, confirmed)) <= 2:
                    game.ctx.log(f"已在两帧地图核对{name}图标 {confirmed}")
                    await game.capture_evidence(f"{kind}_located", fresh=False)
                    return confirmed
        if before is not None:
            change = map_motion(before, pixels)
            history.append(round(change, 4))
            unchanged = unchanged + 1 if change < 0.012 else 0
            game.ctx.log(f"查找{name}，第 {attempt} 次拖图后地图变化 {change:.1%}")
            if unchanged >= 2:
                await game.capture_evidence(f"{kind}_pan_stalled", frame=frame)
                raise TaskError(
                    "map_pan_stalled",
                    f"查找{name}时连续两次拖图未见位移，请确认地图可拖动，或手动传送后选择已在电话亭",
                    details={"change": history},
                )
        if attempt < 5:
            if before is None:
                await game.capture_evidence(f"{kind}_pan_start", frame=frame)
            before = pixels
            start, end = ((0.31, 0.24), (0.73, 0.81)) if unchanged else ((0.18, 0.18), (0.80, 0.84))
            await game.drag(start, end, settle=0.55)
    raise TaskError(
        "overworld_map_location", f"拖图后仍未同时确认演训场路网和{name}图标", details={"change": history}
    )


def phone_state(words, can_teleport):
    words = [normalized_text(word) for word in words]
    if any(any(lock in text for lock in ("未激活", "尚未激活", "未解锁", "尚未解锁")) for text in words):
        return "locked"
    if can_teleport:
        return "active"
    return "unknown"


async def select_map_point(game, x, y, title, *, allow_map_label=True):
    if not await tap_landmark(game, (x, y), "phone" if title == "电话亭" else "camp"):
        raise TaskError("overworld_map_location", f"请重新定位{title}图标")
    if not await game.find(title, PANEL, contains=True, fresh=True):
        if await cancel_pin_editor(game):
            raise TaskError("overworld_map_location", f"未确认{title}图标")
        # Stacked points (including a user pin) can open a list at the click.
        choice = await game.find(title, (0.09, 0.10, 0.62, 0.76)) if allow_map_label else None
        if choice:
            await game.tap(choice.x, choice.y)
    await game.wait_text(title, PANEL, contains=True, timeout=6)


async def phone_gate(game, *, teleport=True, depart_if_here=False, map_open=False, after_teleport=None):
    from .overworld_patrol import arrow

    game.overworld_phone_spawn = False
    if map_open:
        await game.wait_text("都市闲趣", MAP_LABEL, contains=True, timeout=6)
    else:
        await open_map(game)
    try:
        x, y = await find_north(game, booth=True)
        here = (
            depart_if_here
            and arrow(reference(await game.frame(fresh=True)), (round(x), round(y))) is not None
        )
        await select_map_point(game, x, y, "电话亭")
    except TaskError as error:
        if error.code not in {"overworld_map_location", "game_page_not_recognized"}:
            raise
        await game.capture_evidence("overworld_phone_unknown", required=True)
        if error.code == "overworld_map_location":
            raise
        raise TaskError(
            "overworld_phone_unknown", "已找到南侧电话亭图标，未能确认电话亭详情面板", details=error.details
        ) from error
    frame = await game.frame(fresh=True)
    button = await game.find("传送", BUTTON, score=0.85)
    bright = False
    if button:
        # The enabled control has a light fill and dark text.
        px, py = int(button.x * frame.width), int(button.y * frame.height)
        patch = frame.pixels[py - 3 : py + 4, px + int(0.035 * frame.width) : px + int(0.055 * frame.width)]
        bright = bool(patch.size and np.mean(patch) > 145)
    labels = await game.texts((0.715, 0.16, 0.277, 0.77))
    state = phone_state([h.text for h in labels if h.score >= 0.78], bright)
    if state == "unknown":
        await game.capture_evidence("overworld_phone_unknown", required=True)
        raise TaskError("overworld_phone_unknown", "电话亭状态未确认")
    if state == "active" and (teleport or here):
        await game.tap(button.x, button.y)
        if after_teleport is not None:
            await after_teleport()
        await game.wait_map()
        game.overworld_phone_spawn = True
    else:
        await game.tap(0.971, 0.052)
        await game.tap(0.955, 0.056)
        await game.wait_map()
    return state


def tracked_quest_row(strip):
    orange = cv2.inRange(cv2.cvtColor(strip, cv2.COLOR_BGR2HSV), (6, 200, 210), (23, 255, 255))
    markers = []
    for c in cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if 35 <= w <= 50 and 35 <= h <= 50 and cv2.contourArea(c) > w * h * 0.62:
            markers.append((x + w / 2, y + h / 2))
    return markers[0] if len(markers) == 1 else None


async def clear_quest(game):
    await game.ensure_map()
    title = (0.035, 0.012, 0.12, 0.10)
    await game.press("j", settle=1.2)
    if not await game.find("全部", title, fresh=True):
        if await game.map_ready():
            game.ctx.log("仍在大世界，重试打开任务页")
            await game.press("j", settle=1.15)
        if not await game.find("全部", title, fresh=True):
            if await game.map_ready():
                await alt_click(game, 0.022, 0.184)
            await game.wait_text("全部", title, timeout=7)
    region = (0.75, 0.86, 0.205, 0.12)
    pixels = reference(await game.frame(fresh=True))
    marker = tracked_quest_row(pixels[180:930, 734:819])
    if marker and not await game.find("取消追踪", region):
        await game.tap(0.28, (180 + marker[1]) / 1080)
        await game.wait_text("取消追踪", region, timeout=5)
    if await game.find("取消追踪", region, fresh=True):
        await game.click_text("取消追踪", region)
        await game.wait_text(["任务追踪", "追踪"], region, timeout=6)
    elif not await game.find(["任务追踪", "追踪"], region):
        raise TaskError("overworld_quest_unknown", "未确认任务页当前追踪状态")
    await game.press("Escape")
    await game.wait_map()


def camp_guidance_visible(pixels):
    center = camp_map_marker(pixels)
    if center is None:
        return False
    x, y = map(round, center)
    path = route_color(pixels[y + 20 : y + 126, x - 10 : x + 11])
    rows = np.count_nonzero(path, axis=1) >= 3
    edges = np.diff(np.r_[False, rows, False].astype(int))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return sum(7 <= length <= 38 for length in runs) >= 2


async def track_ground(game, *, reuse_guidance=False):
    await open_map(game)
    try:

        async def resume_guidance():
            if reuse_guidance:
                for _ in range(2):
                    if camp_guidance_visible(reference(await game.frame(fresh=True))):
                        await game.press("Escape", settle=0.45)
                        await game.wait_map()
                        return True
                    await asyncio.sleep(0.18)
            return False

        if reuse_guidance:
            for attempt in range(2):
                if await resume_guidance():
                    return
                x, y = await find_north(game, booth=False)
                if await resume_guidance():
                    return
                try:
                    await select_map_point(game, x, y, "废弃演训场", allow_map_label=False)
                    break
                except TaskError as error:
                    if error.code not in {"overworld_map_location", "game_page_not_recognized"}:
                        raise
                    # The pin editor can animate in after the first title read.
                    # Cancel it and drop the old map coordinates before looking again.
                    for _ in range(2):
                        if await cancel_pin_editor(game):
                            break
                        await asyncio.sleep(0.18)
                    if await resume_guidance():
                        return
                    if attempt == 1:
                        raise
        else:
            x, y = await find_north(game, booth=False)
            await select_map_point(game, x, y, "废弃演训场")
        if not await game.find("取消追踪", BUTTON, fresh=True):
            await game.click_text("追踪", BUTTON, timeout=5)
        await game.wait_text("取消追踪", BUTTON, timeout=5)
        pixels = reference(await game.frame(fresh=True))
        sx, sy = int(x), int(y)
        path = pixels[sy + 22 : min(1060, sy + 196), max(0, sx - 13) : min(1920, sx + 14)]
        if not path.size or cv2.countNonZero(route_color(path)) < 45:
            raise TaskError("overworld_guidance_missing", "演训场已选中，青蓝色导航线未确认")
        await game.tap(0.971, 0.052)
        await game.tap(0.955, 0.056)
        await game.wait_map()
    except TaskError:
        await game.capture_evidence("overworld_track_failed", required=True)
        raise


async def untrack_ground(game):
    title = "废弃演训场"

    async def wait_camp_panel():
        try:
            await game.wait_text(title, PANEL, contains=True, timeout=3)
        except TaskError as error:
            if error.code != "game_page_not_recognized":
                raise
            return False
        return True

    async def select_visible_camp(point):
        if not await tap_landmark(game, point, "camp"):
            return False
        if await wait_camp_panel():
            return True
        if await cancel_pin_editor(game):
            return False
        # A stacked icon can bring up a list before the location panel.
        choice = await game.find(title, (0.09, 0.10, 0.62, 0.76), fresh=True)
        if choice is None:
            return False
        await game.tap(choice.x, choice.y, settle=0.65)
        return await wait_camp_panel()

    async def select_camp():
        if await game.find(title, PANEL, contains=True, fresh=True):
            return
        pixels = reference(await game.frame(fresh=True))
        projected = camp_map_marker(pixels)
        visible = landmark_icon(pixels, projected, "camp") if projected is not None else None
        if visible is not None and await select_visible_camp(visible):
            return
        for attempt in range(2):
            if await game.find(title, PANEL, contains=True, fresh=True):
                return
            try:
                point = await find_north(game, booth=False)
            except TaskError as error:
                if error.code != "overworld_map_location":
                    raise
            else:
                if await select_visible_camp(point):
                    return
            if attempt == 0:
                game.ctx.log("演训场面板尚未打开，按新画面重新查找营地图标")
        raise TaskError("overworld_map_location", "重新选择演训场后仍未打开地点面板")

    await open_map(game)
    try:
        await select_camp()
        button = await game.wait_text(["取消追踪", "追踪"], BUTTON, timeout=5)
        if normalized_text(button.text) == "取消追踪":
            await game.tap(button.x, button.y, settle=0.65)
            try:
                await game.wait_text("追踪", BUTTON, timeout=3)
            except TaskError as error:
                if error.code != "game_page_not_recognized" or await game.find(
                    title, PANEL, contains=True, fresh=True
                ):
                    raise
                await select_camp()
                await game.wait_text("追踪", BUTTON, timeout=5)
    except TaskError as error:
        if error.code in {"overworld_map_location", "game_page_not_recognized"}:
            evidence = await game.capture_evidence("overworld_untrack_failed", fresh=False, required=True)
            if evidence:
                error.details.setdefault("untrack_evidence", evidence)
        raise
    await game.ensure_map()


async def mount(game, *, recover_spawn=False, booth_strafe_seconds=1.30):
    await game.tap(0.5, 0.5, button="middle")
    control = game.input
    from_booth = recover_spawn and getattr(game, "overworld_phone_spawn", False)
    # From the south booth, A crosses the red shoulder and W faces uphill.
    # Bikes summoned too close to the curb can be boarded but cannot start auto-drive.
    await control.hold("a", booth_strafe_seconds if from_booth else 0.9)
    await control.hold("w", 0.85)
    for attempt in range(2):
        await game.press("t")
        try:
            await game.wait_text("驾驶", INTERACT, timeout=7)
            break
        except TaskError as error:
            if error.code != "game_page_not_recognized":
                raise
            if attempt == 0 and from_booth:
                from .overworld_field import field_hud

                if field_hud(reference(await game.frame(fresh=True))):
                    game.ctx.log("电话亭旁未出现驾驶提示，后退离开建筑后重新召唤一次")
                    await control.hold("s", 0.85)
                    continue
            await game.capture_evidence("overworld_mount_missing", required=True)
            trigger_state = {
                "map_ready": await game.map_ready(),
                "interact_texts": [h.text for h in await game.texts(INTERACT, fresh=False)],
                "drive_help_texts": [h.text for h in await game.texts(DRIVE_HELP, fresh=False)],
            }
            raise TaskError(
                "overworld_bike_missing",
                "未看到驾驶提示，请确认已配置支持智能驾驶的当前载具",
                details={"trigger_state": trigger_state},
            ) from error
    await game.press("f", settle=1.5)
    await game.wait_text("下车", DRIVE_HELP, contains=True, timeout=10)


async def restart_ride(game, on_arrival=None):
    # Only dismount after confirming the vehicle is parked with auto-drive off.
    if not await game.find("开启智能驾驶", DRIVE_HELP, contains=True, fresh=True):
        raise TaskError("overworld_drive_unconfirmed", "校正方向前未确认智能驾驶已关闭")
    game.ctx.log("智能驾驶已关闭，回电话亭向车道内多走一步再出发")
    await game.press("f")
    await game.wait_map()
    if await phone_gate(game) != "active":
        raise TaskError("overworld_drive_unconfirmed", "校正朝向时未确认原电话亭")
    await track_ground(game, reuse_guidance=True)
    await mount(game, recover_spawn=True, booth_strafe_seconds=1.55)
    await autodrive(game, retry=False, on_arrival=on_arrival)


async def wait_smart_drive_off(game, timeout):
    try:
        await game.wait_text("开启智能驾驶", DRIVE_HELP, contains=True, timeout=timeout)
    except TaskError as error:
        if error.code != "game_page_not_recognized" or not await game.dismiss_reward():
            raise
        await game.wait_text("开启智能驾驶", DRIVE_HELP, contains=True, timeout=timeout)


async def autodrive(game, *, retry=True, on_arrival=None):
    await wait_smart_drive_off(game, 8)
    await game.press("t", settle=1.3)
    try:
        await game.wait_text("退出智能驾驶", DRIVE_HELP, contains=True, timeout=9)
    except TaskError as error:
        if error.code != "game_page_not_recognized" or not await game.find(
            "开启智能驾驶", DRIVE_HELP, contains=True, fresh=True
        ):
            raise
        if not retry:
            await game.capture_evidence("overworld_bike_smart_drive_off", required=True)
            raise TaskError(
                "overworld_drive_unconfirmed", "重新召唤摩托后智能驾驶仍未开启", details=error.details
            ) from error
        # Still parked with smart driving OFF. Reset via the same verified spawn
        # rather than toggling T while a driving request may already be active.
        return await restart_ride(game, on_arrival)
    until = time.monotonic() + 135
    previous, still, off_route, travelled = None, 0, 0, False
    for _ in range(70):
        frame = reference(await game.frame(fresh=True))
        mini = cv2.cvtColor(frame[46:212, 58:234], cv2.COLOR_BGR2GRAY)
        if previous is not None:
            delta = cv2.absdiff(mini, previous)
            changed = np.mean(delta > 22) > 0.045
            travelled |= changed
            still = 0 if changed else still + 1
        previous = mini
        guidance = route_color(frame[43:221, 60:244])
        off_route = 0 if cv2.countNonZero(guidance) >= 24 else off_route + 1
        if travelled and road_arrival(frame) and await game.find("开启智能驾驶", DRIVE_HELP, contains=True):
            if on_arrival:
                await on_arrival()
            await leave_parked_bike(game)
            return
        if still >= 7 or off_route >= 6 or time.monotonic() >= until:
            break
        await asyncio.sleep(1.8)
    if retry:
        if await game.dismiss_reward() and await resume_parking(game):
            if on_arrival:
                await on_arrival()
            return
        if await game.find("退出智能驾驶", DRIVE_HELP, contains=True, fresh=True):
            await game.press("t")
        await wait_smart_drive_off(game, 6)
        await game.input.hold("Space", 1.8)
        return await restart_ride(game, on_arrival)
    raise TaskError("overworld_drive_unconfirmed", "重新对正后仍未确认公路停车点")


def stopped_meter(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.matchTemplate(gray, template("zero_speed"), cv2.TM_CCOEFF_NORMED).max() >= 0.93


async def resume_parking(game):
    from .overworld_field import field_hud

    pixels = reference(await game.frame(fresh=True))
    if not road_arrival(pixels):
        return False
    if field_hud(pixels):
        return True
    if stopped_meter(pixels[935:1007, 890:1010]):
        await leave_parked_bike(game)
        return True
    return False


async def leave_parked_bike(game):
    from .overworld_field import field_hud

    # The completion prompt appears while the speedometer can still read 007.
    # A parked frame can also have unreadable white driving hints in sunlight.
    deadline = time.monotonic() + 18
    stable = attempts = 0
    previous = None
    while time.monotonic() < deadline:
        pixels = reference(await game.frame(fresh=True))
        if field_hud(pixels):
            return
        if not road_arrival(pixels):
            await asyncio.sleep(0.4)
            continue
        at_zero = stopped_meter(pixels[935:1007, 890:1010])
        road = cv2.resize(pixels[432:730, 320:790], (70, 45))
        static = previous is not None and np.mean(cv2.absdiff(road, previous)) < 2.4
        previous = road
        stable = stable + 1 if static else 0
        # Alternate dashboards can use the stable road and native dismount hint.
        parked = at_zero or (stable >= 4 and await game.find("下车", DRIVE_HELP, contains=True))
        if parked and attempts < 3:
            attempts += 1
            game.ctx.log(f"停车点已确认停稳，第 {attempts} 次下车")
            await game.input.hold("f", 0.23)
            await asyncio.sleep(1.2)
        else:
            await asyncio.sleep(0.45)
    await game.capture_evidence("overworld_dismount_unconfirmed")
    raise TaskError("overworld_dismount_unconfirmed", "到达停车点后未确认下车")
