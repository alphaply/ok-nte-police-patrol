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
        self.description = "从废弃演训场南侧电话亭出发。支持 Windows 端游和 OK-NTE 云游戏，每次一轮。"
        self.support_schedule_task = True
        self.icon = str(Path(__file__).with_name("patrol.svg"))
        self.instructions = (
            "中文界面，16:9，至少 1920×1080，界面缩放和热键用默认值。"
            "先激活南侧电话亭，把支持智能驾驶的摩托车设为 T 当前载具。"
            "默认完整巡场并消星。需要排查时可选自检或电话亭核对。"
            "端游请保持前台，云游戏请保持游戏标签页可见。日常任务与一次性任务分别配置。"
        )
        self.default_config.update(DEFAULTS)
        self.config_description.update(DESCRIPTIONS)
        self.config_type.update(
            {key: {"type": "drop_down", "options": list(choices)} for key, choices in CHOICES.items()}
        )
        self._active_input = None
        self._daily = None

    def on_create(self):
        super().on_create()
        from .patrol.daily import register

        try:
            self._daily = register(self)
        except Exception as error:
            self.log_warning(f"本版 OK-NTE 没有可用的日常任务扩展入口，可从一次性任务启动。{error}")

    def run(self):
        super().run()
        return self.do_run()

    def do_run(self):
        from .patrol.native import NativeGame
        from .patrol.report import Run
        from .patrol.run import run_guarded

        routine = self._daily.routine if self._daily else None
        daily = getattr(routine, "_active_routine_task", None) is self
        owner = routine if daily else self
        settings = Options.parse(self.config)
        report = Run(self, settings.mode)
        report.data["entry"] = "daily" if daily else "onetime"
        game = None
        try:
            cloud = None
            if self.is_browser():
                from .patrol.cloud import CloudSession

                report.data["device"] = "browser"
                cloud = CloudSession(self.executor.interaction)
                report.log("使用 OK-NTE 已连接的云游戏画面")
            else:
                report.data["device"] = "windows"
                if not callable(getattr(self.executor.interaction, "move_mouse_relative", None)):
                    raise TaskError("device", "请选择 Windows 异环端游或 OK-NTE 云游戏")
                if not self.bring_to_front(after_sleep=0.25):
                    raise Stopped("未能将异环窗口置于前台")
            game = NativeGame(self, settings, report, owner=owner, cloud=cloud)
            self._active_input = game.input
            with game.input.active():
                summary = asyncio.run(run_guarded(game))
            report.finish("success", summary)
            return True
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
            if daily:
                # Continuing with unrelated daily clicks on a map, in a car or
                # in detention is unsafe. Leave control with the user on failure.
                raise TaskDisabledException(detail) from err
            raise
        finally:
            if game:
                game.input.release_now()
            self._active_input = None

    def on_destroy(self):
        if self._active_input:
            self._active_input.stop("插件已卸载")
        if self._daily:
            self._daily.detach(self)
            self._daily = None
        from .patrol.detector import unload

        unload()
        super().on_destroy()
