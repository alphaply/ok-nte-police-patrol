"""Input and video coordinates for OK-NTE's already connected Playwright session."""

import asyncio
import threading
import time
from urllib.parse import urlsplit

from .errors import TaskError

# All input stays on the existing game page. No automatic connection, login, reload or payment.
_SURFACE = """() => {
    if (document.hidden) return {error:'云游戏标签页已隐藏'};
    const video = document.querySelector('#gameVideo video,video#WelinkGameVideo')
        || document.querySelector('#gameVideo canvas,canvas#WelinkGameVideo');
    if (!video) return {error:'未找到云游戏画面，请先进入大世界'};
    const r=video.getBoundingClientRect();
    const isVideo=video.tagName==='VIDEO';
    if (isVideo && (video.readyState<2 || !video.videoWidth || video.ended || video.paused))
        return {error:'云游戏视频未开始或已暂停'};
    return {rect:[r.x,r.y,r.width,r.height],viewport:[innerWidth,innerHeight],
        clock:isVideo ? video.currentTime : null};
}"""

_RELATIVE = """([dx,dy]) => {
    if (document.hidden) return false;
    const layer = document.pointerLockElement || document.getElementById('gamePlayLayer')
        || document.getElementById('WelinkGameVideo')
        || document.querySelector('#gameVideo video,#gameVideo canvas,#gameVideo');
    if (!layer || !layer.isConnected) return false;
    const r = layer.getBoundingClientRect();
    if (r.width<1 || r.height<1) return false;
    layer.dispatchEvent(new MouseEvent('mousemove',{bubbles:true,view:window,
        clientX:r.x+r.width/2,clientY:r.y+r.height/2,movementX:dx,movementY:dy}));
    return true;
}"""


class CloudSession:
    def __init__(self, channel):
        self.capture = getattr(channel, "capture", None)
        self.page = getattr(self.capture, "page", None)
        self.loop = getattr(self.capture, "loop", None)
        if self.page is None or self.loop is None or not self.loop.is_running():
            raise TaskError("cloud_session", "未连接 OK-NTE 云游戏，请在宿主内启动云游戏并进入大世界")
        self._key = getattr(channel, "_map_key", None)
        if not callable(self._key):
            raise TaskError("cloud_channel", "云游戏键盘接口不兼容，请更新 OK-NTE")
        self.bounds = None
        self.viewport = None
        self._lock = threading.Lock()
        self._next = 0.0
        self._clock = None
        self._last_change = 0.0
        self._reason = None

    def _connected(self):
        if not self.loop.is_running() or self.capture.page is not self.page or self.page.is_closed():
            return False
        url = urlsplit(self.page.url)
        return (
            url.scheme == "https"
            and url.hostname == "yh.wanmei.com"
            and (url.path == "/cloud" or url.path.startswith("/cloud/"))
        )

    def _call(self, factory, *, release=False):
        if not release and not self._connected():
            raise RuntimeError("云游戏连接已改变")

        async def action():
            if not release and not self._connected():
                raise RuntimeError("云游戏连接已改变")
            return await factory()

        if not self.loop.is_running():
            raise RuntimeError("云游戏输入通道已关闭")
        job = action()
        try:
            future = asyncio.run_coroutine_threadsafe(job, self.loop)
        except RuntimeError:
            job.close()
            raise
        try:
            return future.result(timeout=1.5)
        except TimeoutError:
            future.cancel()
            raise

    def stop_reason(self):
        if self._reason:
            return self._reason
        if not self._connected():
            return "OK-NTE 云游戏连接中断或页面已切换"
        now = time.monotonic()
        with self._lock:
            if self._reason or now < self._next:
                return self._reason
            self._next = now + 0.30
            try:
                view = self._call(lambda: self.page.evaluate(_SURFACE))
                self._reason = self._validate(view, now)
            except Exception:
                self._reason = "无法核对云游戏画面，已停止输入"
            return self._reason

    def _validate(self, view, now):
        if view.get("error"):
            return view["error"]
        vw, vh = map(int, view["viewport"])
        x, y, w, h = (round(v) for v in view["rect"])
        if min(x, y) < 0 or x + w > vw or y + h > vh or w < 1280 or h < 720 or abs(w / h - 16 / 9) > 0.01:
            return "请让云游戏完整显示 16:9 画面，推荐 OK-NTE 默认 1920×1080"
        if self.bounds is not None and (self.bounds != (x, y, w, h) or self.viewport != (vw, vh)):
            return "云游戏画面位置或尺寸变化，请重新开始"
        self.bounds = (x, y, w, h)
        self.viewport = (vw, vh)
        stamp = view.get("clock")
        if stamp is not None:
            if stamp != self._clock:
                self._clock, self._last_change = stamp, now
            elif now - self._last_change > 3:
                return "云游戏视频超过 3 秒没有更新"
        return None

    def crop(self, frame):
        if not self.bounds or (frame.shape[1], frame.shape[0]) != self.viewport:
            raise TaskError("no_video", "云游戏截图与浏览器视口不一致，请使用 OK-NTE 默认窗口尺寸")
        x, y, w, h = self.bounds
        return frame[y : y + h, x : x + w]

    def point(self, x, y):
        left, top, w, h = self.bounds
        return left + min(w - 1, round(x * w)), top + min(h - 1, round(y * h))

    def send_key_down(self, key):
        try:
            self._call(lambda: self.page.keyboard.down(self._key(key)))
            return True
        except Exception:
            return False

    def send_key_up(self, key):
        # Best effort on the original page only. Never forward a key to a new session.
        if self.page.is_closed():
            return False
        try:
            self._call(lambda: self.page.keyboard.up(self._key(key)), release=True)
            return True
        except Exception:
            return False

    def move_mouse_relative(self, dx, dy):
        try:
            return self._call(lambda: self.page.evaluate(_RELATIVE, [dx, dy])) is True
        except Exception:
            return False
