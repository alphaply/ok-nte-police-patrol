from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from plugin.patrol.modules.overworld_v2 import parking


@pytest.mark.parametrize(
    ("point", "heading", "steer"),
    [
        ((0.27554, 1.58059), 272.54, "a"),  # Round 2 hit the right guardrail on this bearing.
        ((0.28000, 1.60200), 245.73, "d"),
        ((0.27300, 1.60300), 250.80, None),
    ],
)
async def test_west_launch_steers_from_actual_pose_to_the_road_turn(monkeypatch, point, heading, steer):
    from plugin.patrol.modules.overworld_v2 import doorstep

    game = SimpleNamespace(ctx=SimpleNamespace(log=lambda _: None))
    pulse = AsyncMock()
    monkeypatch.setattr(doorstep, "pulse_throttle", pulse)
    launch = await doorstep.launch_toward_west(game, (point, heading))
    assert launch["point"] == point and launch["heading"] == heading
    assert pulse.await_args.kwargs["steer_key"] == steer
    assert pulse.await_args.args[1] > 0
    _, aim, _ = doorstep._course("公路直行", point, heading)
    assert aim == pytest.approx(doorstep.bearing_deg(point, doorstep.ROAD_TURN) % 360.0)


def test_upper_hill_turns_north_before_the_tree_seen_in_round_16():
    from plugin.patrol.modules.overworld_v2 import doorstep

    _, aim, speed = doorstep._course("上坡", (0.439, 1.132), 72.0)
    assert aim < 65.0 and speed == 43.0
    _, _, lower_speed = doorstep._course("上坡", (0.352, 1.183), 65.0)
    assert lower_speed == 54.0


def test_gate_bend_leaves_room_on_both_sides_of_the_successful_line():
    from plugin.patrol.modules.overworld_v2 import doorstep

    _, inside_aim, _ = doorstep._course("门前", (0.475, 1.106), 34.0)
    _, outside_aim, _ = doorstep._course("门前", (0.484, 1.123), 74.0)
    _, straight_aim, _ = doorstep._course("门前", (0.519, 1.066), 17.0)
    assert 60.0 < inside_aim < 82.0
    assert 20.0 < outside_aim < 44.0
    assert abs(straight_aim) < 14.0


async def test_upper_tree_backoff_confirms_location_and_actual_motion(monkeypatch):
    from plugin.patrol.modules.overworld_v2 import doorstep, driving

    game = SimpleNamespace(
        input=AsyncMock(), gate_obstacle_recoveries=[], ctx=SimpleNamespace(log=lambda *_: None)
    )
    maps = AsyncMock(side_effect=[((0.484, 1.123), 74.0), ((0.461, 1.128), 48.0)])
    monkeypatch.setattr(doorstep, "vehicle_map_fix", maps)
    monkeypatch.setattr(doorstep, "_brake_to_rest", AsyncMock())
    retreat = AsyncMock()
    monkeypatch.setattr(driving, "recover_from_stuck", retreat)
    assert await doorstep._back_from_slope_tree(game) == ((0.461, 1.128), 48.0)
    assert maps.await_count == 2 and retreat.await_count == 1
    assert game.gate_map_phase == "driving" and game.gate_obstacle_recoveries[0]["before"] == (0.484, 1.123)


@pytest.mark.parametrize(
    ("start", "cleared", "turn", "seconds"),
    [
        (((0.50097, 1.08704), 48.5), ((0.490, 1.099), 72.0), 31.5, 2.0),
        (((0.350, 1.166), 15.0), ((0.345, 1.181), 38.0), 80.0, 1.6),
    ],
)
async def test_slope_tree_reverses_toward_open_ground_from_measured_pose(
    monkeypatch, start, cleared, turn, seconds
):
    from plugin.patrol.modules.overworld_v2 import doorstep, driving

    game = SimpleNamespace(
        input=AsyncMock(), gate_obstacle_recoveries=[], ctx=SimpleNamespace(log=lambda _: None)
    )
    monkeypatch.setattr(doorstep, "vehicle_map_fix", AsyncMock(side_effect=[start, cleared]))
    monkeypatch.setattr(doorstep, "_brake_to_rest", AsyncMock())
    retreat = AsyncMock()
    monkeypatch.setattr(driving, "recover_from_stuck", retreat)
    assert await doorstep._back_from_slope_tree(game) == cleared
    retreat.assert_awaited_once_with(game, 1, turn_error=turn, reverse_sec=seconds)


@pytest.mark.parametrize(
    ("point", "heading", "passes"),
    [
        ((0.52275, 0.99613), 357.85, True),
        ((0.52469, 0.99226), 355.81, True),
        ((0.5237, 0.9942), 345.0, True),
        ((0.5237, 0.9942), 344.9, False),
        ((0.5350, 0.9942), 0.0, False),
        ((0.518, 0.959), 0.0, False),
    ],
)
def test_demo_stop_uses_its_measured_position_and_final_heading(point, heading, passes):
    assert parking.DOORSTEP.accepts(point, heading) is passes


def test_demo_stop_can_adjust_on_the_outer_side_of_the_door():
    point = (0.5237, 1.017)
    assert not parking.can_align_parking(point)
    step, turn = parking.parking_move(point, 0.0, 900.0, entrance=True, parking_target=parking.DOORSTEP)
    assert turn == 0 and step == pytest.approx(1.017 - 0.9942)
