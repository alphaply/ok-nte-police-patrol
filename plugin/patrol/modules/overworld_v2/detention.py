import asyncio
import re
from functools import lru_cache
from pathlib import Path

import cv2

from ...assets_io import read_image
from ...combat.combat_hud import portrait_state
from ...common.visual import normalized_text
from ...errors import TaskError
from ..overworld.overworld_navigation import phone_gate, reference
from .vehicle_control import safe_abort

DIALOGUE_SPEAKER = (0.42, 0.70, 0.16, 0.10)
DIALOGUE_BODY = (0.10, 0.78, 0.80, 0.11)
CELL_INTERACTION = (0.56, 0.49, 0.27, 0.10)
DIALOGUE_OPTIONS = (0.68, 0.48, 0.30, 0.32)
REMAINING_DAYS = (0.29, 0.42, 0.31, 0.13)
CELL_KEYS = (0.68, 0, 0.31, 0.10)
OVERWORLD_ONLY_KEYS = frozenset({"F1", "F2", "F3", "F4", "C"})
MAP_DISTRICT = (0.05, 0.025, 0.18, 0.09)
FINE_MODAL_ROI = (0.22, 0.28, 0.56, 0.45)
FINE_MODAL_CONFIRM_ROI = (0.50, 0.60, 0.26, 0.12)
FINE_OPTION = ["我想交罚款", "我想交罚款。"]


@lru_cache(maxsize=1)
def minimap_stripes():
    path = Path(__file__).resolve().parents[2] / "assets" / "detention_minimap.png"
    return read_image(str(path))


async def detention_portraits(game, *, allow_courtyard=False):
    pixels = reference(await game.frame())
    active, usable, _ = portrait_state(pixels)
    if active is None:
        return 0
    count = sum(value is True for value in usable)
    template = minimap_stripes()
    if template is None:
        raise TaskError("resource_missing", "缺少拘留所小地图识别素材")
    score = cv2.matchTemplate(pixels[44:114, 62:206], template, cv2.TM_CCOEFF_NORMED).max()
    if not (allow_courtyard and count >= 2) and score < 0.44:
        if not await game.find("管教", CELL_INTERACTION, score=0.90):
            return 0
    controls = {
        normalized_text(hit.text).upper() for hit in await game.texts(CELL_KEYS) if hit.score >= 0.60
    }
    if controls & OVERWORLD_ONLY_KEYS:
        return 0
    if count == 1 and score >= 0.85:
        # The cell rails are visible even when B or Esc fades. The map title is checked before bail.
        return 1
    return count if {"B", "ESC"} <= controls else 0


def fine_amount(body):
    match = re.search(r"你应缴的罚款金额为(\d+(?:,\d{3})*)方斯", body)
    if match and "羁押期提前结束" in body and "确定缴纳吗" in body:
        amount = int(match[1].replace(",", ""))
        return amount if amount > 0 else None
    return None


def release_dialogue(body):
    return ("本次羁押" in body and "文明市民" in body) or (
        "羁押期限已满" in body and "依法将你释放" in body
    )


async def guard_dialogue_body(game):
    if not await game.find("管教", DIALOGUE_SPEAKER, score=0.88):
        return ""
    hits = await game.texts(DIALOGUE_BODY)
    return "".join(normalized_text(hit.text) for hit in hits if hit.score >= 0.80)


async def detention_dialogue(game):
    body = await guard_dialogue_body(game)
    return (
        any(phrase in body for phrase in ("海特洛市治安拘留所", "实际羁押期限", "是否明白"))
        or fine_amount(body) is not None
        or release_dialogue(body)
    )


async def _check_fine_limit(game, amount):
    limit = getattr(game, "detention_fine_limit", None)
    if amount is None or amount <= 0:
        await safe_abort(game, "overworld_v2_detention_fine_unconfirmed", "没有确认正数罚款金额")
    if limit is None or amount > limit:
        await safe_abort(game, "overworld_v2_fine_limit", f"罚款 {amount} 方斯超出本轮剩余额度 {limit}")


async def _confirm_fine_modal(game, *, known_amount=None) -> int | None:
    """Confirm the `缴纳罚款 / 是否缴纳罚款，办理解除羁押手续？` modal popup when present."""
    find = getattr(game, "find", None)
    if not callable(find):
        return None
    if not await find(["缴纳罚款", "解除羁押"], FINE_MODAL_ROI, contains=True, score=0.80):
        return None
    modal_hits = await game.texts(FINE_MODAL_ROI)
    joined = "".join(normalized_text(hit.text) for hit in modal_hits if hit.score >= 0.75)
    match = re.search(r"(\d{1,3}(?:,\d{3})+|\d{3,})", joined)
    amount = int(match.group(1).replace(",", "")) if match else known_amount
    if not amount:
        await safe_abort(game, "overworld_v2_detention_fine_unconfirmed", "罚款窗口未读到应缴金额")
    await _check_fine_limit(game, amount)
    if known_amount is not None and amount != known_amount:
        await safe_abort(
            game,
            "overworld_v2_detention_fine_changed",
            "罚款确认金额与原对白不一致",
            state={"dialogue_amount": known_amount, "modal_amount": amount},
        )
    confirm = await find(["确认", "确定"], FINE_MODAL_CONFIRM_ROI, score=0.80)
    if confirm is not None:
        await game.tap(confirm.x, confirm.y, settle=1.0)
        return amount
    return None


async def detention_entry(game):
    return (
        bool(await detention_portraits(game, allow_courtyard=True))
        or await detention_dialogue(game)
        or bool(await game.find("呼叫管教", CELL_INTERACTION, score=0.90))
        or bool(await game.find(["缴纳罚款", "解除羁押"], FINE_MODAL_ROI, contains=True, score=0.80))
    )


async def rest_on_bed_and_approach_door(game):
    control = game.input
    await game.wait_text("休息", CELL_INTERACTION, timeout=5)
    await game.press("f", settle=1.0)
    await game.wait_text("剩余羁押天数", REMAINING_DAYS, contains=True, timeout=30)
    await asyncio.sleep(1.5)
    await control.hold("w", 0.87)
    await asyncio.sleep(0.5)
    await control.hold("d", 0.48)


async def rest_after_intake(game, body):
    if "海特洛市治安拘留所" in body:
        await game.wait_text("床休息", DIALOGUE_BODY, contains=True, timeout=6)
        await game.tap(0.50, 0.84, settle=0.8)
    await game.wait_text("是否明白", DIALOGUE_BODY, contains=True, timeout=8)
    await game.tap(0.50, 0.84, settle=1.2)

    control = game.input
    # Follow the measured path from the fixed intake camera to the near side
    # of the bed. The middle click aligns with the preceding movement.
    for key, seconds in (("w", 0.50), ("d", 0.68), ("d", 0.29), ("w", 0.33), ("a", 1.16), ("s", 0.18)):
        await control.hold(key, seconds)
        await asyncio.sleep(0.5)
    await game.tap(0.50, 0.50, button="middle", settle=0.6)
    for key, seconds in (("w", 0.82), ("d", 0.48), ("s", 0.43), ("d", 0.44), ("w", 0.32)):
        await control.hold(key, seconds)
        await asyncio.sleep(0.5)
    await rest_on_bed_and_approach_door(game)


async def wait_for_release(game, amount):
    for _ in range(20):
        await game.frame(fresh=True)
        if release_dialogue(await guard_dialogue_body(game)):
            await game.tap(0.50, 0.84, settle=1.0)
        elif await game.map_ready():
            return "world"
        elif await detention_portraits(game, allow_courtyard=True) >= 2:
            return "courtyard"
        await asyncio.sleep(0.6)
    try:
        await game.wait_map(timeout=45)
        return "world"
    except TaskError as error:
        if error.code != "map_not_ready":
            raise
        await safe_abort(
            game,
            "overworld_v2_detention_release_unconfirmed",
            "已提交缴费，尚未确认出狱",
            evidence_label="overworld_v2_detention_release_unconfirmed",
            state={"amount": amount},
        )


async def pay_fine(game, body):
    modal_amount = await _confirm_fine_modal(game)
    if modal_amount is not None:
        return modal_amount
    if any(phrase in body for phrase in ("海特洛市治安拘留所", "实际羁押期限", "是否明白")):
        await rest_after_intake(game, body)
        await game.wait_text("呼叫管教", CELL_INTERACTION, timeout=8)
    elif not body and await detention_portraits(game) == 1:
        if await game.find("休息", CELL_INTERACTION):
            await rest_on_bed_and_approach_door(game)
            await game.wait_text(["呼叫管教", "管教"], CELL_INTERACTION, timeout=8)
        elif not await game.find(["呼叫管教", "管教"], CELL_INTERACTION):
            await game.input.hold("w", 0.80)
            await game.input.hold("d", 0.34)
            if not await game.find(["呼叫管教", "管教"], CELL_INTERACTION, fresh=True):
                # Nighttime cell before resting: step back from bars and right to the bed.
                await game.input.hold("s", 1.0)
                await asyncio.sleep(0.3)
                for _ in range(3):
                    await game.input.hold("d", 0.6)
                    if await game.find("休息", CELL_INTERACTION, fresh=True):
                        break
                await rest_on_bed_and_approach_door(game)
            await game.wait_text(["呼叫管教", "管教"], CELL_INTERACTION, timeout=8)
    if await game.find("呼叫管教", CELL_INTERACTION, fresh=True):
        await game.press("f", settle=0.8)
        await game.wait_text("管教", CELL_INTERACTION, timeout=14)
    if await game.find("管教", CELL_INTERACTION, fresh=True):
        await game.press("f", settle=0.8)
        await game.wait_text(FINE_OPTION, DIALOGUE_OPTIONS, timeout=8)
    if await game.find("管教", DIALOGUE_SPEAKER, fresh=True, score=0.88):
        option = await game.find(FINE_OPTION, DIALOGUE_OPTIONS)
        if option:
            await game.tap(option.x, option.y, settle=0.8)
            await game.wait_text("确定缴纳吗", DIALOGUE_BODY, contains=True, timeout=12)

    await game.frame(fresh=True)
    amount = fine_amount(await guard_dialogue_body(game))
    confirm = await game.find(["我确定", "我确定。"], DIALOGUE_OPTIONS, score=0.88)
    if amount is None or confirm is None:
        await safe_abort(
            game,
            "overworld_v2_detention_fine_unconfirmed",
            "未确认管教的缴费金额和出狱选项",
            evidence_label="overworld_v2_detention_fine_unconfirmed",
        )
    await _check_fine_limit(game, amount)
    await game.capture_evidence("overworld_v2_detention_fine", fresh=False, required=True)
    await game.tap(confirm.x, confirm.y, settle=0.8)
    await game.frame(fresh=True)
    await _confirm_fine_modal(game, known_amount=amount)
    return amount


async def leave_detention(game, *, teleport=False):
    """Verify and pay the current detention fine once, then confirm release."""
    await game.input.release()
    if game.detention_fine_limit <= 0:
        raise TaskError("detention_manual", "已被拘留, 自动交罚款未启用, 请手动处理")
    try:
        await game.frame(fresh=True)
        body = await guard_dialogue_body(game)
        if teleport and body and any(t in body for t in ("海特洛市治安拘留所", "实际羁押期限", "是否明白")):
            for _ in range(6):
                await game.tap(0.50, 0.84, settle=0.55)
                await game.frame(fresh=True)
                body = await guard_dialogue_body(game)
                if not body:
                    break
        portraits = await detention_portraits(game, allow_courtyard=True)
        if teleport and not body and portraits == 1:
            # Selecting a booth from the detention map opens the bail modal directly.
            await game.press("m", settle=0.65)
            await game.wait_text("拘留所", MAP_DISTRICT, contains=True, timeout=8)
            paid = None

            async def confirm_departure():
                nonlocal paid
                await game.wait_text(["缴纳罚款", "解除羁押"], FINE_MODAL_ROI, contains=True, timeout=8)
                paid = await _confirm_fine_modal(game)
                if paid is None:
                    await safe_abort(
                        game, "overworld_v2_detention_fine_unconfirmed", "未确认传送时的罚款窗口"
                    )

            phone = await phone_gate(game, teleport=True, map_open=True, after_teleport=confirm_departure)
            if paid is None or phone != "active":
                await safe_abort(game, "overworld_v2_detention_phone_locked", "未从拘留所传送至电话亭")
            await game.capture_evidence("overworld_v2_detention_released", fresh=True, required=True)
            game.record_fine(paid)
            return {
                "released": True,
                "fine": paid,
                "currency": "方斯",
                "scene": "world",
                "phone": phone,
                "arrival": "演训场南侧电话亭",
            }
        if portraits >= 2 and not body:
            amount, scene = None, "courtyard"
        else:
            amount = None if release_dialogue(body) else await pay_fine(game, body)
            scene = await wait_for_release(game, amount)
        await game.capture_evidence("overworld_v2_detention_released", fresh=False, required=True)
        if amount:
            game.record_fine(amount)
        result = {"released": True, "fine": amount, "currency": "方斯", "scene": scene}
        if teleport:
            if scene == "courtyard":
                await game.press("m", settle=0.65)
                await game.wait_text("拘留所", MAP_DISTRICT, contains=True, timeout=8)
            result["phone"] = await phone_gate(game, teleport=True, map_open=scene == "courtyard")
            if result["phone"] != "active":
                await safe_abort(
                    game,
                    "overworld_v2_detention_phone_locked",
                    "已确认出狱，演训场南侧电话亭尚未激活",
                    evidence_label="overworld_v2_detention_phone_locked",
                    state=result,
                )
            result["arrival"] = "演训场南侧电话亭"
        return result
    finally:
        await game.input.release()
