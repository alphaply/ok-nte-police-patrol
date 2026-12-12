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
            harness.init_ok(config)
            try:
                from ok import og

                manager = og.task_manager
                entry = manager.imported_scripts[manifest["file_name"]]
                assert not entry["errors"], entry["errors"]
                (task,) = entry["tasks"]
                assert task in harness.ok.task_executor.onetime_tasks
                assert task.config["取车失败重试次数"] == 0
                assert task.config["罚款总上限（方斯）"] == 0
                assert len(task.config_type["编队"]["options"]) == 8
                assert Path(task.icon).is_file()
                from importlib import import_module

                mod = import_module(".patrol.run", type(task).__module__.rsplit(".", 1)[0])
                mod.detector.warm_up()
                assert len(mod.build_demo_route()) == 17
                from unittest.mock import Mock, patch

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
                # Run the task once ourselves, outside the executor polling loop.
                task.executor.onetime_tasks.remove(task)
                assert task.config["运行到"] == mod.PREFLIGHT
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
                    task._enabled = True
                    task.run()
                    task._enabled = False
                assert "自检通过" in task.info["本轮结果"], task.info
                assert len(list(Path(tmp).rglob("report.json"))) == 1
                print("HOST PASS", task.name, manifest["version"], len(task.default_config), "options")
            finally:
                harness.destroy_ok()
        finally:
            os.chdir(root)


if __name__ == "__main__":
    host, archive = map(lambda s: Path(s).resolve(), sys.argv[1:])
    sys.argv = sys.argv[:1]
    check(host, archive)
