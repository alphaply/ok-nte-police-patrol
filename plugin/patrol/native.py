"""Windows OK-NTE adapter. No separate browser, account session or input hooks."""

import asyncio
import re
import threading
import time
from contextlib import contextmanager

import cv2
import numpy as np

from .common.account_guard import account_in_use
from .common.visual import FULL, GameFrame, TextHit, normalized_text, pixel_roi
from .errors import Stopped, TaskError
from .modules.overworld.overworld_field import field_hud
from .modules.overworld.overworld_navigation import (
    MAP_LABEL,
    PANEL,
    find_north,
    map_zoom_controls,
    open_map,
    phone_gate,
)
from .modules.overworld.overworld_patrol import arrow
from .options import AUTO


class NativeInput:
    """Track only keys we pressed. Key-up must still work after executor cancellation."""

    def __init__(self, task):
        self.task = task
        self.executor = task.executor
        self.channel = task.executor.interaction
        self.keys = set()
        self.lock = threading.RLock()
        self.reason = None
        self.done = threading.Event()
        self.watch = None

    @property
    def held(self):
        with self.lock:
            return set(self.keys)

    def _stop_reason(self):
        if self.executor.exit_event.is_set() or not self.task._enabled:
            return "任务已停止"
        job = self.executor.current_job
        if job is not None and job.cancel_requested:
            return "任务已取消"
        if (
            self.executor.paused
            and not self.executor.debug_mode
            and not (job is not None and job.ignore_pause)
        ):
            return "已暂停。为防止续跑时错位，本轮已结束"
        if self.executor.interaction is not self.channel or not self.task.is_foreground():
            return "游戏窗口失去焦点或输入目标改变，本轮已结束"
        return None

    def check(self):
        if self.reason:
            raise Stopped(self.reason)
        reason = self._stop_reason()
        if reason:
            self.stop(reason)
            raise Stopped(reason)

    def stop(self, reason):
        with self.lock:
            self.reason = self.reason or reason
            self.release_now()

    def _watch_cancel(self):
        # Also release held keys if the executor is inside a blocking capture/OCR on pause.
        while not self.done.wait(0.04):
            try:
                self.check()
            except Stopped:
                return
            except Exception:
                self.stop("无法继续确认游戏窗口")
                return

    @contextmanager
    def active(self):
        self.check()
        self.watch = threading.Thread(target=self._watch_cancel, name="NTEPatrolStop", daemon=True)
        self.watch.start()
        try:
            yield
        finally:
            self.done.set()
            self.release_now()
            self.watch.join(timeout=1)

    def release_now(self):
        with self.lock:
            for key in tuple(self.keys):
                try:
                    if self.channel.send_key_up(key) is not False:
                        self.keys.discard(key)
                except Exception:
                    continue
            if self.keys:
                self.reason = self.reason or "松键未确认，请手动检查键盘状态"

    async def release(self):
        self.release_now()

    @staticmethod
    def _name(key):
        k = key.lower()
        return {"escape": "esc", "shiftleft": "shift", "shiftright": "shift"}.get(k, k)

    async def key_down(self, key):
        key = self._name(key)
        with self.lock:
            self.check()
            if key not in self.keys:
                self.keys.add(key)
                if self.channel.send_key_down(key) is False:
                    self.stop(f"按键 {key} 发送失败")
                    raise Stopped(self.reason)

    async def key_up(self, key):
        key = self._name(key)
        with self.lock:
            if key in self.keys:
                if self.channel.send_key_up(key) is False:
                    self.stop(f"按键 {key} 释放失败")
                    raise Stopped(self.reason)
                self.keys.discard(key)

    async def hold(self, key, seconds):
        await self.key_down(key)
        try:
            await asyncio.sleep(seconds)
        finally:
            await self.key_up(key)

    async def move_relative(self, dx, dy):
        self.check()
        if not self.channel.move_mouse_relative(int(dx), int(dy)):
            raise TaskError("overworld_v2_camera_stalled", "相对鼠标移动未送达")


class NativeGame:
    use_door_tiles = True

    def __init__(self, task, options, run):
        self.task, self.options, self.ctx = task, options, run
        self.input = NativeInput(task)
        self.current = None
        self.frame_id = 0
        self.width = self.height = 0
        self.ocr_lock = threading.Lock()
        self.detention_fine_limit = options.budget
        self.manual_start = options.start != AUTO

    def record_fine(self, amount):
        self.detention_fine_limit -= amount
        self.ctx.data["fines"].append(amount)
        self.ctx.log(f"确认出狱，已缴 {amount} 方斯，剩余上限 {self.detention_fine_limit}")
        self.ctx.flush()

    async def frame(self, *, fresh=False):
        self.input.check()
        if not fresh and self.current is not None:
            return self.current
        await asyncio.sleep(0)
        self.input.check()
        frame = self.task.executor.next_frame(time_out=1.5)
        self.input.check()
        if frame is None or frame.ndim != 3 or frame.shape[2] not in (3, 4):
            self.input.stop("游戏截图不可用")
            raise Stopped(self.input.reason)
        h, w = frame.shape[:2]
        if w < 1920 or h < 1080 or abs(w / h - 16 / 9) > 0.005:
            raise TaskError("resolution", f"当前为 {w}×{h}，请用 16:9、1920×1080 或更高分辨率")
        if self.width and (w, h) != (self.width, self.height):
            self.input.stop("运行中分辨率发生变化")
            raise Stopped(self.input.reason)
        self.width, self.height = w, h
        captured_at = time.monotonic()
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if (w, h) != (1920, 1080):
            frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)
        else:
            frame = frame.copy()
        self.frame_id += 1
        self.current = GameFrame(frame, b"", 1920, 1080, captured_at, video_frames=self.frame_id)
        return self.current

    def _ocr(self, pixels):
        with self.ocr_lock:
            if self.input.reason:
                raise Stopped(self.input.reason)
            return self.task.ocr(frame=np.ascontiguousarray(pixels), threshold=0.48, target_height=0)

    async def texts(self, region=FULL, *, fresh=False):
        frame = await self.frame(fresh=fresh)
        if region not in frame.regions:
            x, y, w, h = pixel_roi(region, 1920, 1080)
            boxes = self._ocr(frame.pixels[y : y + h, x : x + w])
            self.input.check()
            hits = [
                TextHit(
                    str(b.name),
                    float(b.confidence),
                    (x + b.x + b.width / 2) / 1920,
                    (y + b.y + b.height / 2) / 1080,
                    b.width / 1920,
                    b.height / 1080,
                )
                for b in boxes
            ]
            if account_in_use(hits):
                self.input.stop("游戏账号在其他设备登录")
                raise Stopped(self.input.reason)
            frame.regions[region] = hits
        return frame.regions[region]

    async def read_pickups(self, crop):
        boxes = await asyncio.to_thread(self._ocr, crop)
        return {
            "texts": [str(b.name) for b in boxes],
            "scores": [float(b.confidence) for b in boxes],
            "boxes": [
                [[b.x, b.y], [b.x + b.width, b.y], [b.x + b.width, b.y + b.height], [b.x, b.y + b.height]]
                for b in boxes
            ],
        }

    async def find(self, labels, region=FULL, *, fresh=False, contains=False, score=0.75):
        wanted = [normalized_text(s) for s in ([labels] if isinstance(labels, str) else labels)]
        for hit in await self.texts(region, fresh=fresh):
            value = normalized_text(hit.text)
            if hit.score >= score and any(s in value if contains else s == value for s in wanted):
                return hit
        return None

    async def wait_text(self, labels, region=FULL, *, timeout=20, contains=False):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            hit = await self.find(labels, region, fresh=True, contains=contains)
            if hit:
                return hit
            await asyncio.sleep(0.2)
        raise TaskError("game_page_not_recognized", f"等待 {labels} 超时")

    async def click_text(self, labels, region=FULL, *, timeout=20, contains=False, settle=0.8):
        hit = await self.wait_text(labels, region, timeout=timeout, contains=contains)
        await self.tap(hit.x, hit.y, settle=settle)
        return hit

    def _point(self, x, y):
        self.input.check()
        if not self.width or not 0 <= x <= 1 or not 0 <= y <= 1:
            raise TaskError("invalid_point", "点击位置超出游戏范围")
        return min(self.width - 1, round(x * self.width)), min(self.height - 1, round(y * self.height))

    async def tap(self, x, y, *, button="left", settle=0.8):
        self.task.click(
            *self._point(x, y), key=button, move=button == "left", move_back=False, down_time=0.052
        )
        self.current = None
        await asyncio.sleep(settle)

    async def drag(self, start, end, *, settle=0.8):
        self.task.swipe(
            *self._point(*start), *self._point(*end), duration=0.45, after_sleep=0, settle_time=0.06
        )
        self.current = None
        await asyncio.sleep(settle)

    async def attack(self, duration):
        self.input.check()
        self.task.click(-1, -1, move=False, down_time=duration)
        self.current = None

    async def wheel(self, dy):
        self.task.scroll(*self._point(0.63, 0.54), -1 if dy > 0 else 1)
        self.current = None

    async def press(self, key, *, settle=0.8):
        await self.input.hold(key, 0.075)
        self.current = None
        await asyncio.sleep(settle)

    async def map_ready(self):
        frame = await self.frame()
        if field_hud(frame.pixels):
            return True
        top = await self.texts((2 / 3, 0, 1 / 3, 1 / 6))
        keys = {
            key
            for h in top
            for key in re.findall(r"(?<![A-Z])(?:ESC|F[1-4]|[BC])(?![A-Z0-9])", h.text.upper())
        }
        if len(keys) < 5 and not ("ESC" in keys and len(keys) >= 4):
            return False
        return any(
            re.search(r"\d+\s*[/|]\s*\d+", h.text) or len(re.sub(r"\D", "", h.text)) >= 6
            for h in await self.texts((1 / 3, 0.9, 1 / 3, 0.08))
        )

    async def wait_map(self, timeout=90, *, exit_dialog=None):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.current = None
            if exit_dialog is not None and await exit_dialog.observe(self):
                await asyncio.sleep(0.5)
                continue
            if await self.map_ready():
                return
            if await self.find("点击空白区域关闭", (0.3, 0.7, 0.4, 0.25), contains=True):
                await self.dismiss_reward(fresh=False)
            await asyncio.sleep(0.45)
        raise TaskError("map_not_ready", "未确认返回大世界")

    async def ensure_map(self):
        async def is_map_open():
            frame = await self.frame()
            return (
                map_zoom_controls(frame.pixels)
                or await self.find("都市闲趣", MAP_LABEL, contains=True)
                or await self.find(["废弃演训场", "电话亭"], PANEL, contains=True)
            )

        await self.frame(fresh=True)
        if await self.map_ready():
            return
        if await is_map_open():
            from .common.map_icons import cancel_pin_editor

            await cancel_pin_editor(self)
            # Collapse a selected marker first, then close the map itself.
            for _ in range(2):
                await self.frame(fresh=True)
                if await self.map_ready() or not await is_map_open():
                    break
                await self.press("Escape", settle=0.55)
        elif await self.find("环期赏令", (0.7, 0.2, 0.28, 0.5), score=0.87):
            await self.press("Escape", settle=0.5)
        await self.wait_map(timeout=6)

    async def phone(self):
        region = (0.7, 0.2, 0.28, 0.5)
        if await self.find("环期赏令", region, fresh=True):
            return
        await self.ensure_map()
        await self.press("Escape")
        await self.wait_text("环期赏令", region, timeout=7)

    async def dismiss_reward(self, *, fresh=True):
        if await self.find(
            ["获得奖励", "奖励获得", "获得物品", "获得道具"], (0.2, 0.08, 0.6, 0.5), fresh=fresh
        ) and await self.find("点击空白区域关闭", (0.3, 0.7, 0.4, 0.25), contains=True):
            await self.tap(0.36, 0.77)
            return True
        return False

    async def start_from_booth(self):
        if not self.manual_start:
            return await phone_gate(self, teleport=True)
        await open_map(self)
        try:
            x, y = await find_north(self, booth=True)
            frame = await self.frame(fresh=True)
            if arrow(frame.pixels, (round(x), round(y))) is None:
                raise TaskError("wrong_start", "未在南侧电话亭旁确认角色，请改用自动传送")
        finally:
            if self.current is not None and map_zoom_controls(self.current.pixels):
                await self.press("Escape", settle=0.5)
        await self.wait_map(timeout=8)
        self.overworld_phone_spawn = True
        self.manual_start = False
        return "active"

    async def capture_evidence(self, label, *, frame=None, fresh=False, required=False):
        if not self.options.screenshots:
            return None
        if frame is None:
            frame = await self.frame(fresh=fresh)
        return self.ctx.save_image(label, frame.pixels)
