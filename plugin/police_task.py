"""Entry point registered by manifest.json. Heavy work starts in the task thread."""

import asyncio
from pathlib import Path

from ok import TaskDisabledException
from src.tasks.BaseNTETask import BaseNTETask
from src.tasks.NTEOneTimeTask import NTEOneTimeTask

from .patrol.errors import Stopped, TaskError
from .patrol.options import CHOICES, DEFAULTS, DESCRIPTIONS, Options


class PolicePatrolTask(NTEOneTimeTask, BaseNTETask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "锄大地 v2（警车版）"
        self.description = "从废弃演训场南侧电话亭出发。Windows 端游前台运行，每次一轮。"
        self.icon = str(Path(__file__).with_name("patrol.svg"))
        self.instructions = (
            "中文界面，16:9，至少 1920×1080，界面缩放和热键用默认值。"
            "先激活南侧电话亭，把支持智能驾驶的摩托车设为 T 当前载具。"
            "可先选「仅自检模型和截图」和「仅核对电话亭和编队」。"
            "运行期间会使用鼠标并切换编队，请勿操作游戏。暂停或切出会结束本轮。"
        )
        self.default_config.update(DEFAULTS)
        self.config_description.update(DESCRIPTIONS)
        self.config_type.update(
            {key: {"type": "drop_down", "options": list(choices)} for key, choices in CHOICES.items()}
        )
        self._active_input = None

    def run(self):
        from .patrol.native import NativeGame
        from .patrol.report import Run
        from .patrol.run import run_guarded

        settings = Options.parse(self.config)
        report = Run(self, settings.mode)
        game = None
        try:
            if self.is_browser():
                raise TaskError("device", "本版适配 Windows 端游，请在 OK-NTE 选择异环游戏窗口")
            super().run()
            if not callable(getattr(self.executor.interaction, "move_mouse_relative", None)):
                raise TaskError("device", "当前输入方式不支持相对鼠标移动，请连接 Windows 异环端游")
            if not self.bring_to_front(after_sleep=0.25):
                raise Stopped("未能将异环窗口置于前台")
            game = NativeGame(self, settings, report)
            self._active_input = game.input
            with game.input.active():
                summary = asyncio.run(run_guarded(game))
            report.finish("success", summary)
        except (Stopped, TaskDisabledException) as err:
            report.finish("stopped", str(err) or "任务已停止")
            raise TaskDisabledException(str(err)) from err
        except Exception as err:
            if isinstance(err, TaskError):
                report.data.update(code=err.code, details=err.details)
            else:
                report.data["code"] = type(err).__name__
            captured = isinstance(err, TaskError) and err.details.get("evidence")
            if game and game.current and settings.screenshots and not game.input.reason and not captured:
                report.save_image("last_frame", game.current.pixels)
            detail = f"{report.data['stage']}中断，{err}"
            report.finish("failed", detail)
            self.log_error(detail)
            raise
        finally:
            if game:
                game.input.release_now()
            self._active_input = None

    def on_destroy(self):
        if self._active_input:
            self._active_input.stop("插件已卸载")
        from .patrol.detector import unload

        unload()
        super().on_destroy()
