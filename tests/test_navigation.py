import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import cv2
import numpy as np
import pytest

from plugin.patrol.cloud import CloudSession
from plugin.patrol.common import party
from plugin.patrol.common.map_icons import landmark_template
from plugin.patrol.errors import Stopped, TaskError
from plugin.patrol.modules.overworld import overworld_navigation as nav
from plugin.patrol.native import NativeInput


def game_with_frames(*frames):
    return NS(
        frame=AsyncMock(side_effect=[NS(pixels=image) for image in frames]),
        ctx=Mock(),
        capture_evidence=AsyncMock(),
        tap=AsyncMock(),
        press=AsyncMock(),
        drag=AsyncMock(),
        find=AsyncMock(return_value=None),
    )


async def test_stalled_city_map_retries_then_stops_without_clicking_any_booth(monkeypatch):
    city = np.zeros((1080, 1920, 3), np.uint8)
    phone = landmark_template("phone")
    h, w = phone.shape[:2]
    city[502 : 502 + h, 780 : 780 + w] = phone
    game = game_with_frames(city, city, city)
    monkeypatch.setattr(nav, "map_zoom_controls", lambda image: True)
    with pytest.raises(TaskError) as error:
        await nav.find_north(game, booth=True)
    assert error.value.code == "map_pan_stalled"
    assert error.value.details["change"] == [0, 0]
    assert game.drag.await_count == 2
    game.tap.assert_awaited_once_with(0.05, 0.67)


async def test_pan_then_recheck_target_against_two_frames(monkeypatch):
    start = np.zeros((1080, 1920, 3), np.uint8)
    moved = start.copy()
    # Render known road contours and a real telephone glyph in synthetic map space.
    road = nav.template("low_roads")
    h, w = road.shape
    moved[272 : 272 + h, 394 : 394 + w] = cv2.cvtColor(road, cv2.COLOR_GRAY2BGR)
    icon = landmark_template("phone")
    ih, iw = icon.shape[:2]
    moved[467 : 467 + ih, 520 : 520 + iw] = icon
    game = game_with_frames(start, moved, moved)
    monkeypatch.setattr(nav, "map_zoom_controls", lambda image: True)
    assert await nav.find_north(game, booth=True) == (535, 482)
    game.drag.assert_awaited_once()
    game.tap.assert_awaited_once_with(0.05, 0.67)


def test_motion_ignores_cursor_and_hud_changes():
    a = np.zeros((1080, 1920, 3), np.uint8)
    b = a.copy()
    b[:135] = 255
    b[380:404, 514:540] = 255
    assert nav.map_motion(a, b) < 0.012
    b[200:650, 390:820] = 90
    assert nav.map_motion(a, b) > 0.012


@pytest.mark.parametrize("retry", [False, True])
async def test_party_only_exits_when_verified(monkeypatch, retry):
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cv2.line(frame, (1823, 53), (1843, 73), (225, 225, 225), 4)
    cv2.line(frame, (1823, 73), (1843, 53), (225, 225, 225), 4)
    world = np.zeros_like(frame)
    monkeypatch.setattr(
        party, "panel_state", lambda f: party.PartyPanel(3, True) if f.pixels is frame else None
    )
    visible = 2 if retry else 1
    game = game_with_frames(*([frame] * visible + [world]))
    game.map_ready = AsyncMock(side_effect=[False] * visible + [True])
    await party.close_party(game)
    assert game.tap.await_count == 1 and game.tap.await_args.args == (1833 / 1920, 63 / 1080)
    assert game.press.await_count == int(retry)
    assert party.party_close_point(NS(pixels=world)) is None


async def test_party_does_not_click_an_unrelated_x():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    cv2.line(frame, (1823, 53), (1843, 73), (225, 225, 225), 4)
    cv2.line(frame, (1823, 73), (1843, 53), (225, 225, 225), 4)
    assert party.party_close_point(NS(pixels=frame)) is None
    game = game_with_frames(frame)
    game.map_ready = AsyncMock(return_value=True)
    await party.close_party(game)
    game.press.assert_not_awaited()
    game.tap.assert_not_awaited()


def make_input():
    channel = Mock()
    channel.capture.get_abs_cords.side_effect = lambda x, y: (x + 499, y + 121)
    executor = NS(interaction=channel, current_job=None, paused=False, exit_event=Mock())
    executor.exit_event.is_set.return_value = False
    task = Mock(executor=executor, _enabled=True)
    task.is_foreground.return_value = True
    return NativeInput(task), channel


async def test_drag_keeps_window_and_desktop_coordinates_aligned(monkeypatch):
    ctl, channel = make_input()
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await ctl.drag_window((346, 194), (1536, 907))
    calls = channel._cursor_sync.set_cursor_pos.call_args_list
    assert calls[0].args == ((845, 315),) and calls[-1].args == ((2035, 1028),)
    assert len(calls) == channel.move.call_count == 25
    channel.mouse_down.assert_called_once_with(346, 194)
    channel.move.assert_called_with(1536, 907, down_btn=1)
    channel.mouse_up.assert_called_once()
    assert not ctl.dragging


async def test_cancelled_drag_always_releases_mouse(monkeypatch):
    ctl, channel = make_input()
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    channel.mouse_down.side_effect = lambda *args: setattr(ctl.task, "_enabled", False)
    with pytest.raises(Stopped):
        await ctl.drag_window((346, 194), (1536, 907))
    channel.mouse_up.assert_called_once()
    assert not ctl.dragging


def test_daily_owner_controls_pause_even_when_child_is_not_queued():
    ctl, _ = make_input()
    ctl.task._enabled = False
    ctl.owner = NS(_enabled=True, _active_routine_task=ctl.task)
    ctl.check()
    ctl.owner._active_routine_task = None
    with pytest.raises(Stopped):
        ctl.check()


def test_cloud_coordinates_and_stalled_video():
    channel = Mock()
    channel.capture.page = Mock(url="https://yh.wanmei.com/cloud/")
    session = CloudSession(channel)
    view = {"rect": [320, 180, 1280, 720], "viewport": [1920, 1080], "clock": 1.0}
    assert session._validate(view, 1) is None
    assert session.crop(np.zeros((1080, 1920, 3), np.uint8)).shape == (720, 1280, 3)
    assert session.point(0.5, 0.5) == (960, 540)
    assert session.point(1, 1) == (1599, 899)
    assert session._validate(view, 4.1)
    assert session._validate({**view, "rect": [321, 180, 1280, 720]}, 4.2)


def test_cloud_refuses_an_unrelated_page_or_missing_session():
    with pytest.raises(TaskError):
        CloudSession(NS(capture=None))
    channel = Mock()
    channel.capture.page = Mock(url="https://example.com/")
    channel.capture.page.is_closed.return_value = False
    session = CloudSession(channel)
    assert session.stop_reason() and session.send_key_down("w") is False
    channel.capture.page.keyboard.down.assert_not_called()
