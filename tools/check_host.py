"""Test the packaged task with OK-NTE's isolated image-only test runtime."""

import os
import sys
import tempfile
from pathlib import Path


def check(host, archive):
    if not (host / "tests/support/ok_runtime.py").exists():
        raise ValueError("Expected OK-NTE checkout with its unittest runtime")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    root = Path.cwd()
    sys.path.insert(0, str(host))
    with tempfile.TemporaryDirectory(prefix="ok-nte-check-", ignore_cleanup_errors=True) as tmp:
        os.chdir(tmp)
        try:
            import ok.test as harness
            from ok.core.script_packager import import_script, inspect_script_archive
            from src.config import config

            import tests  # noqa: F401

            manifest = inspect_script_archive(archive)
            ok, message, folder = import_script(str(archive))
            assert ok, message
            assert Path(folder).resolve().is_relative_to(Path(tmp))
            config = dict(config)
            config["template_matching"] = dict(
                config["template_matching"], template_folder=str(host / "assets/templates")
            )
            config["custom_tabs"] = []
            config["plugin_repositories"] = []
            from unittest.mock import Mock, patch

            import ok as host_api

            original_ok = host_api.OK
            # The stock image harness drops all built-ins. Keep exactly the real
            # DailyRoutineTask ahead of plugin import, without starting LauncherTask.
            daily_specs = [row for row in config["onetime_tasks"] if row[1] == "DailyRoutineTask"]
            assert len(daily_specs) == 1

            def runtime(settings):
                return original_ok({**settings, "onetime_tasks": daily_specs})

            with patch.object(host_api, "OK", runtime):
                harness.init_ok(config)
            try:
                from ok import og

                manager = og.task_manager
                entry = manager.imported_scripts[manifest["file_name"]]
                assert not entry["errors"], entry["errors"]
                (task,) = entry["tasks"]
                assert task in harness.ok.task_executor.onetime_tasks
                assert task.support_schedule_task and task._daily
                routine = task._daily.routine
                key = "nte_police_patrol"
                assert routine.task_for_id(key) is task
                assert routine.normalize_items()[-1] == {"id": key, "enabled": False}
                assert task.config["取车失败重试次数"] == 0
                assert task.config["罚款总上限（方斯）"] == 0
                assert len(task.config_type["编队"]["options"]) == 8
                assert Path(task.icon).is_file()
                from importlib import import_module

                mod = import_module(".patrol.run", type(task).__module__.rsplit(".", 1)[0])
                mod.detector.warm_up()
                assert len(mod.build_demo_route()) == 17
                import cv2
                import numpy as np
                from ok import DoNothingInteraction

                assert isinstance(task.executor.interaction, DoNothingInteraction)
                sample = np.zeros((1080, 1920, 3), np.uint8)
                cv2.putText(
                    sample,
                    "ESC   F1  F2   F3  F4",
                    (1300, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.4,
                    (255, 255, 255),
                    3,
                )
                assert task.config["运行到"] == mod.FULL
                assert routine.daily_task_config(key, task)["运行到"] == mod.FULL
                task.scene.set_game_capture_ready(True)
                task.executor.interaction.move_mouse_relative = Mock(
                    side_effect=AssertionError("unexpected movement")
                )
                task.executor.connected = lambda: True
                task.executor.next_frame = lambda **kw: sample.copy()
                task.bring_to_front = lambda **kw: True
                task.is_foreground = lambda: True
                task.sleep = lambda t: None
                with patch.dict(os.environ, {"LOCALAPPDATA": tmp}):
                    # Run each task outside the executor polling loop, without keyboard access.
                    task.executor.onetime_tasks.remove(task)
                    task.config["运行到"] = mod.PREFLIGHT
                    try:
                        task._enabled = True
                        task.run()
                    finally:
                        task._enabled = False
                        task.executor.onetime_tasks.append(task)
                    assert "自检通过" in task.info["本轮结果"], task.info
                    task.config["运行到"] = mod.FULL
                    routine.set_item_enabled(key, True)
                    reordered = routine.normalize_items()
                    reordered.insert(0, reordered.pop())
                    routine.set_items(reordered)
                    daily_config = routine.daily_task_config(key, task)
                    daily_config["运行到"] = mod.PREFLIGHT
                    daily_config["编队"] = "第 3 队"
                    assert task.config["运行到"] == mod.FULL
                    task.executor.onetime_tasks.remove(routine)
                    routine.ensure_main = Mock()
                    try:
                        routine._enabled = True
                        routine._run_routine_task(key, task)
                    finally:
                        routine._enabled = False
                        task.executor.onetime_tasks.append(routine)
                    assert routine.task_status[key].name == "SUCCESS"
                    assert task.config["运行到"] == mod.FULL
                assert "自检通过" in task.info["本轮结果"], task.info
                assert len(list(Path(tmp).rglob("report.json"))) == 2
                if os.environ.get("PATROL_TEST_EDGE") == "1":
                    import asyncio

                    from cloud_check import check_cloud

                    with patch.dict(os.environ, {"LOCALAPPDATA": tmp}):
                        asyncio.run(check_cloud(task))
                # The host normalizes built-in rows before plugin import on every start.
                task.on_destroy()
                assert key not in routine.entries_by_id()
                routine.on_create()
                task.on_create()
                assert routine.normalize_items()[0] == {"id": key, "enabled": True}
                assert routine.daily_task_config(key, task)["运行到"] == mod.PREFLIGHT
                assert routine.daily_task_config(key, task)["编队"] == "第 3 队"
                assert routine.task_for_id(key) is task
                print("DAILY PASS", "default full, initially disabled, order, settings, execution, reload")
                print("HOST PASS", task.name, manifest["version"], len(task.default_config), "options")
            finally:
                harness.destroy_ok()
        finally:
            os.chdir(root)


if __name__ == "__main__":
    host, archive = map(lambda s: Path(s).resolve(), sys.argv[1:])
    sys.argv = sys.argv[:1]
    check(host, archive)
