import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
import pytest

from plugin.patrol import native, run
from plugin.patrol.errors import Stopped, TaskError
from plugin.patrol.modules.overworld_v2 import detention
from plugin.patrol.options import DIRECT, HERE, PREFLIGHT, SEARCH, Options
from plugin.patrol.report import Run


def game_stub(tmp_path, **config):
    channel = Mock()
    executor = SimpleNamespace(
        exit_event=threading.Event(),
        current_job=None,
        paused=False,
        debug_mode=False,
        interaction=channel,
        next_frame=Mock(),
    )
    task = Mock(executor=executor, _enabled=True)
    task.is_foreground.return_value = True
    options = Options.parse(config)
    game = native.NativeGame(task, options, Run(task, options.mode, base=tmp_path))
    return game, channel


def test_first_run_requires_no_game_input_or_spending():
    opt = Options.parse({})
    assert opt.mode == PREFLIGHT
    assert (opt.budget, opt.max_pickup_retries) == (0, 0)
    assert (opt.team_slot, opt.member_slot, opt.has_canhong) == (None, 1, True)
    opt = Options.parse(
        {"编队": "第 6 队", "出场角色": "4 号位", "取车方式": DIRECT, "电话亭左移（毫秒）": 1450}
    )
    assert (opt.team_slot, opt.member_slot, opt.has_canhong, opt.strafe) == (6, 4, False, 1.45)


def test_windows_locked_report_has_fallback(tmp_path, monkeypatch):
    game, _ = game_stub(tmp_path)
    monkeypatch.setattr(type(tmp_path), "replace", Mock(side_effect=PermissionError("locked")))
    game.ctx.finish("success", "complete")
    (backup,) = game.ctx.folder.glob("report-*.json")
    assert json.loads(backup.read_text("utf-8"))["status"] == "success"


@pytest.mark.parametrize(
    "values",
    [
        {"编队": "第 7 队"},
        {"取车方式": DIRECT, "编队": SEARCH},
        {"罚款总上限（方斯）": True},
        {"罚款总上限（方斯）": -1},
        {"取车失败重试次数": 3},
        {"镜头每度移动量": float("nan")},
        {"统计素材": "false"},
        {"出场角色": "0 号位"},
    ],
)
def test_reject_bad_config(values):
    with pytest.raises(TaskError):
        Options.parse(values)


@pytest.mark.parametrize("event", ["pause", "focus", "disable", "job", "exit", "change"])
async def test_release_keys_on_host_interruption(tmp_path, event):
    game, channel = game_stub(tmp_path)
    ctl, executor = game.input, game.task.executor
    await ctl.key_down("W")
    await ctl.key_down("w")
    await ctl.key_down("ShiftLeft")
    if event == "pause":
        executor.paused = True
    if event == "focus":
        game.task.is_foreground.return_value = False
    if event == "disable":
        game.task._enabled = False
    if event == "job":
        executor.current_job = SimpleNamespace(cancel_requested=True)
    if event == "exit":
        executor.exit_event.set()
    if event == "change":
        executor.interaction = Mock()
    with pytest.raises(Stopped):
        await ctl.key_down("D")
    assert not ctl.held
    assert [c.args[0] for c in channel.send_key_down.call_args_list] == ["w", "shift"]
    assert sorted(c.args[0] for c in channel.send_key_up.call_args_list) == ["shift", "w"]
    with pytest.raises(Stopped):
        await game.tap(0.5, 0.5, settle=0)
    game.task.click.assert_not_called()


async def test_watchdog_releases_through_blocking_capture(tmp_path):
    game, channel = game_stub(tmp_path)
    done = threading.Event()
    channel.send_key_up.side_effect = lambda key: done.set()
    with game.input.active():
        await game.input.key_down("w")
        game.task.executor.paused = True
        assert done.wait(1.0)
        assert not game.input.held
        assert game.input.reason
    assert not game.input.watch.is_alive()


async def test_cancellation_interrupts_long_leg_without_issuing_recovery(tmp_path, monkeypatch):
    game, channel = game_stub(tmp_path)

    async def leg(game):
        await game.input.key_down("a")
        game.task.is_foreground.return_value = False
        await asyncio.sleep(10)

    monkeypatch.setattr(run, "execute", leg)
    monkeypatch.setattr(run, "recover_failure", AsyncMock())
    with pytest.raises(Stopped):
        await asyncio.wait_for(run.run_guarded(game), 1)
    run.recover_failure.assert_not_called()
    channel.send_key_up.assert_called_once_with("a")


async def test_ocr_screen_scaling_and_evidence_mask(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.full((1440, 2560, 4), 253, np.uint8)
    game.task.ocr.return_value = [
        SimpleNamespace(x=140, y=32, width=104, height=44, name="编 队", confidence=0.92)
    ]
    hit = await game.find("编队", (0.5, 0.5, 0.25, 0.25))
    assert hit.x == pytest.approx(0.6)
    assert hit.y == pytest.approx(0.55)
    await game.texts((0.5, 0.5, 0.25, 0.25))
    game.task.ocr.assert_called_once()
    assert game.task.ocr.call_args.kwargs["frame"].shape == (270, 480, 3)
    frame = game.current
    await game.tap(hit.x, hit.y, settle=0)
    assert game.task.click.call_args.args == (1536, 792)
    assert game.current is None
    name = await game.capture_evidence("现场/安全", frame=frame)
    game.ctx.finish("success", "测试")
    data = json.loads((game.ctx.folder / "report.json").read_text("utf-8"))
    assert data["images"] == [name] and data["status"] == "success"
    image = cv2.imdecode(np.frombuffer((game.ctx.folder / name).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert image[-20:].max() < 10 and frame.pixels[-1].min() == 253


async def test_on_other_device_notice_no_more_input(tmp_path):
    game, _ = game_stub(tmp_path)
    game.task.executor.next_frame.return_value = np.zeros((1080, 1920, 3), np.uint8)
    game.task.ocr.return_value = [
        SimpleNamespace(
            x=600,
            y=510,
            width=690,
            height=45,
            confidence=0.97,
            name="账号已在其他设备登录，此客户端被强制下线",
        )
    ]
    with pytest.raises(Stopped):
        await game.texts()
    assert game.input.reason
    game.task.click.assert_not_called()


async def test_manual_start_requires_player_near_booth(tmp_path, monkeypatch):
    game, channel = game_stub(tmp_path, 起点=HERE)
    game.task.executor.next_frame.return_value = np.zeros((1080, 1920, 3), np.uint8)
    monkeypatch.setattr(native, "open_map", AsyncMock())
    monkeypatch.setattr(native, "find_north", AsyncMock(return_value=(700, 370)))
    monkeypatch.setattr(native, "arrow", lambda *args: None)
    with pytest.raises(TaskError, match="未在南侧电话亭旁"):
        await game.start_from_booth()
    channel.send_key_down.assert_not_called()
    game.task.click.assert_not_called()
    assert game.manual_start


async def test_zero_budget_stops_before_detention_dialogue(tmp_path):
    game, channel = game_stub(tmp_path)
    with pytest.raises(TaskError, match="自动交罚款未启用"):
        await detention.leave_detention(game, teleport=True)
    channel.send_key_down.assert_not_called()
    game.task.click.assert_not_called()
    game.task.executor.next_frame.assert_not_called()


async def test_total_budget_checked_before_modal_confirmation(tmp_path):
    game, _ = game_stub(tmp_path, **{"罚款总上限（方斯）": 1000, "保留现场截图": False})
    game.record_fine(800)
    game.find = AsyncMock(return_value=SimpleNamespace(x=0.8, y=0.8))
    game.texts = AsyncMock(return_value=[SimpleNamespace(text="缴纳罚款 300", score=0.97)])
    with pytest.raises(TaskError, match="超出本轮剩余额度"):
        await detention._confirm_fine_modal(game)
    assert game.detention_fine_limit == 200 and game.ctx.data["fines"] == [800]
    game.task.click.assert_not_called()
