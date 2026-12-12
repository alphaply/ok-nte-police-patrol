import re

from ..errors import TaskError
from .visual import normalized_text

NOTICE_REGION = (480 / 1920, 450 / 1080, 960 / 1920, 175 / 1080)


def account_in_use(hits):
    # Require both clauses in the central notice body from one supplied frame.
    # A generic exit/confirmation heading or "other device" mention is not enough.
    body = sorted(
        (hit for hit in hits if hit.score >= 0.9 and 0.2 < hit.x < 0.8 and 0.42 < hit.y < 0.58),
        key=lambda hit: (round(hit.y / 0.025), hit.x),
    )
    text = re.sub(r"[，,。.!！；;：:]", "", normalized_text("".join(hit.text for hit in body)))
    return re.fullmatch(r"账号已在其他设备登[录陆]此客户端被强制下线", text) is not None


async def stop_if_account_in_use(game, hits):
    if account_in_use(hits):
        await game.input.release()
        # Existing queue isolation holds this account until manual login succeeds;
        # it does not automatically reconnect or take over the other device.
        raise TaskError(
            "account_in_use",
            "游戏提示账号已在其他设备登录并强制下线；已停止本账号，请确认空闲后再手动登录",
            "waiting_login",
        )
