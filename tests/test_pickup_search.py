from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from plugin.patrol.common.exit_dialog import EXIT_REGION, tutorial_card
from plugin.patrol.common.visual import TextHit
from plugin.patrol.errors import TaskError
from plugin.patrol.modules.overworld_v2 import vision
from plugin.patrol.modules.overworld_v2 import workflow as flow


def test_lights_alone_do_not_start_tracking(monkeypatch):
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    glint = vision.PoliceCarDetection(
        (0.4625, 0.315), (0.4234, 0.264, 0.078, 0.102), -2.6, 0.008, 1, 8, 67, 604
    )
    monkeypatch.setattr(vision, "detect_police_car", lambda _: glint)
    assert vision.find_cruiser(pixels, []) is None
    # The same evidence can corroborate a vehicle, but never a separate car.
    car = vision.PoliceCarDetection((0.46, 0.42), (0.34, 0.29, 0.24, 0.26), -2.8, 0.0624, 0.7, 0, 0, 0)
    assert vision.find_cruiser(pixels, [car]) is car
    other = vision.PoliceCarDetection((0.77, 0.42), (0.65, 0.29, 0.24, 0.26), 19, 0.0624, 0.7, 0, 0, 0)
    assert vision.find_cruiser(pixels, [other]) is None


def test_front_grille_strobes_still_confirm_a_car():
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    car = vision.PoliceCarDetection((0.5, 0.55), (0.25, 0.40, 0.50, 0.30), 0, 0.15, 0.95, 0, 0, 0)
    pixels[609:618, 720:739] = (255, 25, 5)
    pixels[610:619, 775:795] = (5, 25, 255)
    assert vision.find_cruiser(pixels, [car]) is car


def test_dark_roof_lenses_need_a_pair_in_the_same_housing():
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    box = (0.14, 0.49, 0.24, 0.25)
    pixels[523:535, 576:594] = (28, 16, 85)
    pixels[523:535, 604:622] = (86, 18, 15)
    assert vision._dim_lightbar(pixels, box)
    pixels[523:535, 604:622] = 0
    pixels[551:563, 604:622] = (86, 18, 15)
    assert not vision._dim_lightbar(pixels, box)


@pytest.mark.parametrize("halo", [(255, 112, 79), (252, 85, 251)])
def test_overexposed_roof_lights_need_two_aligned_cores_and_coloured_glow(halo):
    patch = np.zeros((300, 480, 3), np.uint8)
    for x in (100, 210):
        patch[22:66, x - 12 : x + 38] = halo
    patch[34:50, 100:124] = 255
    assert not vision._flared_lightbar(patch)
    patch[32:48, 210:234] = 255
    assert vision._flared_lightbar(patch)
    patch[patch[:, :, 1] < 190] = 0
    assert not vision._flared_lightbar(patch)


@pytest.fixture
def road(monkeypatch):
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    frame = SimpleNamespace(pixels=pixels)
    game = SimpleNamespace(
        input=AsyncMock(),
        ctx=Mock(),
        current=frame,
        options=SimpleNamespace(camera_scale=7),
        use_door_tiles=False,
        frame=AsyncMock(return_value=frame),
        press=AsyncMock(),
        capture_evidence=AsyncMock(return_value="locked.jpg"),
        texts=AsyncMock(return_value=[]),
    )
    party = SimpleNamespace(active_slot=1, hp_fraction=1.0, is_wiped=False)
    monkeypatch.setattr(flow.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(flow, "read_party_vitality", lambda _: party)
    monkeypatch.setattr(flow, "stealth_ready", lambda _: False)
    monkeypatch.setattr(flow, "road_cross_section", lambda _: None)
    monkeypatch.setattr(flow, "vehicle_candidates", lambda _: [])
    monkeypatch.setattr(flow, "find_cruiser", lambda *_: None)
    monkeypatch.setattr(flow, "patrol_indicator_side", lambda _: None)
    monkeypatch.setattr(flow, "bike_offset", lambda _: None)
    monkeypatch.setattr(flow, "_launch_locked_cruiser", AsyncMock(return_value={"boarded": True}))
    return game


async def test_car_in_front_is_seen_before_any_turn(road, monkeypatch):
    car = vision.PoliceCarDetection((0.65, 0.54), (0.50, 0.37, 0.30, 0.34), 10.5, 0.102, 0.48, 0, 0, 0)
    monkeypatch.setattr(flow, "detect_wanted_state", lambda _: SimpleNamespace(active=True))
    monkeypatch.setattr(flow, "find_cruiser", lambda *_: car)
    road.police_allow_stealth = False
    result = await flow.stage_observe_stealth(road)
    assert result["direct_approach_box"] == car.bbox
    assert road.police_scout_lock[0] is car and road.police_search_side == 1
    road.input.move_relative.assert_not_awaited()


async def test_lost_scout_rechecks_front_then_continues_until_drive_row(road, monkeypatch):
    car = vision.PoliceCarDetection((0.6, 0.55), (0.46, 0.4, 0.28, 0.3), 7, 0.084, 0.95, 0, 0, 0)
    road.police_scout_lock = (car, road.current.pixels, flow.time.monotonic() - 5)
    turns = []
    prompt = SimpleNamespace(pixels=road.current.pixels.copy())

    async def scan(game, before, side, degrees, **kwargs):
        turns.append(side * degrees)
        return prompt if len(turns) == 5 else road.current

    monkeypatch.setattr(flow, "_scan_road_sector", scan)
    monkeypatch.setattr(flow, "selected_drive_row", lambda p: p is prompt.pixels)
    monkeypatch.setattr(flow, "scenery_shift", lambda *_: 0.12)
    result = await flow._approach_police_car(road, attempts=range(1, 30))
    assert result["boarded"]
    assert turns[:4] == [15, -15, -15, 15] and abs(turns[-1]) == 45
    assert any(d.get("lost_front") for d in result["decisions"])
    assert result["decisions"][-1]["box"] is None
    road.input.hold.assert_not_awaited()
    road.press.assert_awaited_once_with("f", settle=0)


@pytest.mark.parametrize(("shift", "turns"), [(0.4, 10), (0.125, 24), (0.03, 30)])
async def test_sweep_uses_observed_displacement_and_has_a_limit(road, monkeypatch, shift, turns):
    scan = AsyncMock(return_value=road.current)
    monkeypatch.setattr(flow, "_scan_road_sector", scan)
    monkeypatch.setattr(flow, "scenery_shift", lambda *_: shift)
    monkeypatch.setattr(flow, "_along_road_key", lambda *_: None)
    monkeypatch.setattr(flow, "selected_drive_row", lambda _: False)
    with pytest.raises(TaskError) as error:
        await flow._approach_police_car(road, attempts=range(1, 2 * (turns + 1) + 1))
    assert error.value.code == "overworld_v2_boarding_failed"
    assert [call.args[2] for call in scan.await_args_list] == [-1] * turns + [1]
    road.input.hold.assert_not_awaited()
    road.press.assert_not_awaited()
    assert road.input.release.await_count >= 1


async def test_mouse_input_without_confirmed_motion_stops(road, monkeypatch):
    monkeypatch.setattr(flow, "scenery_shift", lambda *_: 0)
    with pytest.raises(TaskError) as error:
        await flow._scan_road_sector(road, road.current.pixels, 1)
    assert error.value.code == "overworld_v2_camera_stalled"
    assert [call.args[0] for call in road.input.move_relative.await_args_list] == [100, 100, 100, 15]
    road.input.release.assert_awaited()


def hit(text, x, y):
    return TextHit(text, 0.99, x, y, 0.05, 0.03)


async def test_generic_confirm_does_not_dismiss_a_card():
    confirm = hit("确定", 0.83, 0.74)
    game = SimpleNamespace(texts=AsyncMock(return_value=[confirm]))
    assert await tutorial_card(game) is None
    game.texts = AsyncMock(side_effect=[[hit("角色教学·法帝娅", 0.35, 0.65)], [confirm, confirm]])
    assert await tutorial_card(game) is None


async def test_tutorial_intro_then_exit_and_verify_stars(road):
    road.find = AsyncMock(return_value=True)
    road.wait_map = AsyncMock()
    road.tap = AsyncMock()
    state = "intro"

    async def texts(region, *, fresh):
        if region == flow.F1_TUTORIAL_TAB_ROI:
            return [hit("角色教学", 0.4, 0.2)]
        if region == flow.F1_TUTORIAL_LIST_ROI:
            return [hit("前往", 0.6, 0.3)]
        if region == EXIT_REGION:
            assert fresh
            if state == "exit":
                return [hit("退出教学", 0.5, 0.4), hit("确认", 0.6, 0.65)]
        elif state == "intro":
            assert not fresh
            return [hit("角色教学·法帝娅", 0.35, 0.65)] if region[0] < 0.5 else [hit("确定", 0.83, 0.74)]
        return []

    async def tap(x, y, **kwargs):
        nonlocal state
        if x == 0.83:
            assert state == "intro" and y == 0.74
            state = "trial"
        elif y == 0.65:
            assert state == "exit"
            state = "world"

    async def escape(key, **kwargs):
        nonlocal state
        assert key == "Escape" and state == "trial"
        state = "exit"

    road.texts = texts
    road.tap.side_effect = tap
    road.press.side_effect = escape
    result = await flow.stage_clear_wanted_via_tutorial(road)
    assert state == "world" and result["wanted_cleared"] and result["stars"] == 0
    road.wait_map.assert_awaited_once()
