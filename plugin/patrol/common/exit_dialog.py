import time

from ..errors import TaskError
from .visual import TextHit, normalized_text

EXIT_REGION = (0.20, 0.22, 0.60, 0.56)
INSTANCE = (
    "退出挑战",
    "退出副本",
    "离开副本",
    "放弃挑战",
    "退出异象空间",
    "离开异象空间",
    "退出教学",
    "退出角色教学",
)
MATCH = ("退出比赛", "离开比赛", "放弃比赛", "退出当前比赛")


async def tutorial_card(game) -> TextHit | None:
    """Inspect the same frame as the exit dialog, before sending Escape."""
    labels = await game.texts((0.21, 0.61, 0.26, 0.09), fresh=False)
    if not any(h.score >= 0.8 and normalized_text(h.text).startswith("角色教学") for h in labels):
        return None
    buttons = [
        h
        for h in await game.texts((0.74, 0.685, 0.18, 0.11), fresh=False)
        if h.score >= 0.8 and normalized_text(h.text) in {"确定", "确认"}
    ]
    return buttons[0] if len(buttons) == 1 else None


def exit_controls(hits, *, match=False) -> tuple[bool, TextHit | None]:
    headings = MATCH if match else INSTANCE
    labels = {"确定", "确认", "退出", "离开"} if match else {"确定", "确认", "退出"}
    recognized = any(
        h.score >= 0.75
        and 0.25 < h.x < 0.75
        and 0.22 < h.y < 0.58
        and any(word in normalized_text(h.text) for word in headings)
        for h in hits
    )
    button_top = 0.48 if match else 0.58
    buttons = [
        h
        for h in hits
        if h.score >= 0.75
        and 0.50 < h.x < 0.80
        and button_top < h.y < 0.78
        and normalized_text(h.text) in labels
    ]
    return recognized, buttons[0] if recognized and len(buttons) == 1 else None


class ExitDialog:
    def __init__(self, *, match=False):
        self.match = match
        self.clicks = 0
        self.last_click = 0.0
        self.last_frame = None

    async def observe(self, game):
        hits = await game.texts(EXIT_REGION, fresh=True)
        recognized, button = exit_controls(hits, match=self.match)
        if button is None:
            return recognized
        frame = getattr(game.current, "video_frames", None)
        if self.clicks and (
            time.monotonic() - self.last_click < 3.0 or (frame is not None and frame == self.last_frame)
        ):
            return True
        if self.clicks >= 3:
            raise TaskError("exit_dialog_stalled", "已点击三次，新的游戏画面仍显示退出弹窗")
        self.clicks += 1
        game.ctx.log(f"已核对退出弹窗，点击右侧「{button.text}」第 {self.clicks} 次")
        await game.tap(button.x, button.y, settle=0.6)
        self.last_frame, self.last_click = frame, time.monotonic()
        return True
