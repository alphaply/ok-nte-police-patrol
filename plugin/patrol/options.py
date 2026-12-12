"""Plain config values shared by the ok-script task card and offline tests."""

from dataclasses import dataclass
from math import isfinite

from .errors import TaskError

AUTO = "自动传送至南侧电话亭"
HERE = "已在南侧电话亭，核对后出发"
FULL = "完整巡场并消星"
CHECK = "仅核对电话亭和编队"
ROAD = "公路下车并取消追踪"
BOARD = "取车后消星"
GATE = "到示范门口后消星"
PREFLIGHT = "仅自检模型和截图，不操作游戏"
CURRENT = "当前队伍"
SEARCH = "自动找残虹"
PRESETS = [f"第 {n} 队" for n in range(1, 7)]
STEALTH = "残虹隐身"
DIRECT = "直接取车"
SLOTS = [f"{n} 号位" for n in range(1, 5)]

CHOICES = {
    "运行到": [FULL, PREFLIGHT, CHECK, ROAD, BOARD, GATE],
    "起点": [AUTO, HERE],
    "编队": [CURRENT, SEARCH, *PRESETS],
    "取车方式": [STEALTH, DIRECT],
    "出场角色": SLOTS,
}
DEFAULTS = {
    **{key: values[0] for key, values in CHOICES.items()},
    "取车失败重试次数": 0,
    "脱困重试次数": 5,
    "本轮时限（分钟）": 30,
    "罚款总上限（方斯）": 0,
    "统计素材": True,
    "保留现场截图": True,
    "电话亭左移（毫秒）": 1300,
    "镜头每度移动量": 7.0,
}
DESCRIPTIONS = {
    "运行到": "默认完整巡场并消星，每次一轮。一次性任务和日常任务分别保存设置，排查时可以选分段运行。",
    "起点": "默认在大世界打开地图并传送。手动起点须站在刚传送到南侧电话亭的位置，别移动。",
    "编队": "可用当前队伍、自动找残虹或切换至第 1–6 队。结束后保留选中的编队。",
    "取车方式": "残虹隐身会在确认一星后使用 G。其他角色请选择直接取车。",
    "出场角色": "核对并切换到指定号位。隐身模式要求这个号位是残虹。",
    "取车失败重试次数": "0–2。仅在确认已消星或出狱回到电话亭后重新开始。",
    "脱困重试次数": "0–5。各段遇阻时尝试恢复的上限。",
    "本轮时限（分钟）": "5–60。包含取车重试，超时立即松键并结束。",
    "罚款总上限（方斯）": "0 表示被拘留时停止。填正整数才允许自动缴费，金额不明或超过剩余额度就停止。",
    "统计素材": "读取左侧获得道具通知，去重后记入本轮报告。可能漏读。",
    "保留现场截图": "在本机保存遮住底部 UID 的关键帧及失败画面。关掉后只写报告。",
    "电话亭左移（毫秒）": "从电话亭离开时按住 A 的时间。范围 500–2500，初次建议 1300。",
    "镜头每度移动量": "用于靠车扫视。默认 7.0，范围 0.5–50。需按游戏鼠标灵敏度校准。",
}


@dataclass(frozen=True)
class Options:
    mode: str
    start: str
    team_slot: int | None
    auto_find: bool
    has_canhong: bool
    member_slot: int
    max_pickup_retries: int
    max_stuck_retries: int
    minutes: int
    budget: int
    pickups: bool
    screenshots: bool
    strafe: float
    camera_scale: float

    @classmethod
    def parse(cls, config):
        values = {key: config.get(key, default) for key, default in DEFAULTS.items()}
        for key, items in CHOICES.items():
            if values[key] not in items:
                raise TaskError("invalid_config", f"请重新选择「{key}」")

        def number(key, lo, hi, *, integer=True):
            raw = values[key]
            if (
                type(raw) not in (int, float)
                or not isfinite(raw)
                or not lo <= raw <= hi
                or (integer and int(raw) != raw)
            ):
                raise TaskError("invalid_config", f"「{key}」应在 {lo} 到 {hi} 之间")
            return int(raw) if integer else float(raw)

        for key in ("保留现场截图", "统计素材"):
            if type(values[key]) is not bool:
                raise TaskError("invalid_config", f"请重新设置「{key}」")
        team = values["编队"]
        stealth = values["取车方式"] == STEALTH
        if team == SEARCH and not stealth:
            raise TaskError("invalid_config", "直接取车请指定当前队伍或第 1–6 队")
        return cls(
            mode=values["运行到"],
            start=values["起点"],
            team_slot=PRESETS.index(team) + 1 if team in PRESETS else None,
            auto_find=team == SEARCH,
            has_canhong=stealth,
            member_slot=SLOTS.index(values["出场角色"]) + 1,
            max_pickup_retries=number("取车失败重试次数", 0, 2),
            max_stuck_retries=number("脱困重试次数", 0, 5),
            minutes=number("本轮时限（分钟）", 5, 60),
            budget=number("罚款总上限（方斯）", 0, 1000000),
            pickups=values["统计素材"],
            screenshots=values["保留现场截图"],
            strafe=number("电话亭左移（毫秒）", 500, 2500) / 1000,
            camera_scale=number("镜头每度移动量", 0.5, 50, integer=False),
        )
