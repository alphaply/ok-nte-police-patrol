import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from plugin.patrol import run
from plugin.patrol.assets_io import read_image
from plugin.patrol.common.party import PartyPanel
from plugin.patrol.errors import TaskError
from plugin.patrol.modules.overworld_v2 import vision
from plugin.patrol.modules.overworld_v2 import workflow as flow
from plugin.patrol.modules.overworld_v2.driving import CruiseResult
from plugin.patrol.options import BOARD, CHECK, CURRENT, FULL, GATE, ROAD, SEARCH, Options
from plugin.patrol.report import Run

FIXTURES = Path(__file__).parent / "fixtures" / "overworld_v2"


def test_vehicle_model_on_cruiser():
    cars = vision.vehicle_candidates(read_image(FIXTURES / "cruiser_under_fire.jpg"))
    assert cars and cars[0].confidence > 0.32
    assert cars[0].center == pytest.approx((0.5022, 0.4928), abs=0.015)


def test_drive_prompt_must_be_selected():
    frame = np.zeros((1080, 1920, 3), np.uint8)
    frame[515:661, 1090:1340] = read_image(FIXTURES / "police_driver_prompt.png")
    assert vision.selected_drive_row(frame)
    key = frame[535:580, 1090:1145].copy()
    frame[535:580, 1090:1145] = 0
    frame[598:643, 1090:1145] = key
    assert not vision.selected_drive_row(frame)
    assert vision.drive_scroll_direction(frame) == -120


@pytest.mark.parametrize(
    ("mode", "expect"),
    [
        (CHECK, ["booth"]),
        (ROAD, ["booth", "road"]),
        (BOARD, ["booth", "road", "clock", "star", "board", "clear"]),
        (GATE, ["booth", "road", "clock", "star", "board", "gate", "clear"]),
        (FULL, ["booth", "road", "clock", "star", "board", "gate", "patrol", "clear"]),
    ],
)
async def test_selected_endpoints_and_final_receipt(tmp_path, monkeypatch, mode, expect):
    # Swap the game-facing stages for deterministic observations, but keep the
    # actual stage sequencing, route construction, callbacks and JSON serialization.
    game = SimpleNamespace(
        ctx=Run(Mock(), mode, base=tmp_path),
        options=Options.parse({"运行到": mode, "统计素材": False}),
        capture_evidence=AsyncMock(return_value="frame.jpg"),
        last_parked_world_map=(100, None, None),
    )
    seen = []

    def stage(key, reply):
        async def do(*args, **kwargs):
            seen.append(key)
            return reply

        return do

    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    party = {"team_slot": 6, "slot": 2, "name": "残虹"}
    monkeypatch.setattr(
        flow, "stage_prepare", stage("booth", {"party_selection": party, "phone": "active"})
    )
    monkeypatch.setattr(flow, "stage_flag_and_camp", stage("road", {}))
    monkeypatch.setattr(flow, "stage_set_camp_time", stage("clock", {}))
    monkeypatch.setattr(flow, "stage_trigger_wanted", stage("star", {}))
    monkeypatch.setattr(
        flow,
        "stealth_and_board",
        stage("board", {"boarded": True, "camp_departure": {"point": [0.2, 1.5]}}),
    )
    monkeypatch.setattr(
        run,
        "drive_to_doorstep",
        stage("gate", {"stopped": True, "gate": run.DOORSTEP.point, "heading": 0.0, "position_error": 0.0}),
    )
    monkeypatch.setattr(
        flow, "stage_clear_wanted_via_tutorial", stage("clear", {"stars": 0, "wanted_cleared": True})
    )
    monkeypatch.setattr(flow, "_brake_to_rest", AsyncMock())
    monkeypatch.setattr(flow, "set_patrol_reference", AsyncMock())
    monkeypatch.setattr(flow, "wait_at_central_parking", AsyncMock(return_value={}))

    async def follow_route(game, legs, *, on_leg_done, **kwargs):
        seen.append("patrol")
        results = []
        assert len(legs) == 17 and legs[0].start == run.DOORSTEP.point
        for leg in legs:
            result = CruiseResult(
                leg.index,
                leg.from_name,
                leg.to_name,
                leg.terrain,
                leg.end,
                3,
                0,
                True,
                heading=0,
                stopped_map_verified=True,
            )
            await on_leg_done(result)
            results.append(result)
        return results

    monkeypatch.setattr(flow, "cruise_circuit", follow_route)
    message = await run.execute(game)
    game.ctx.finish("success", message)
    assert seen == expect
    receipt = json.loads((game.ctx.folder / "report.json").read_text("utf-8"))
    assert receipt["attempts"][0]["party"] == party
    if mode == FULL:
        assert receipt["patrol"]["legs_completed"] == 17
        assert len(receipt["patrol"]["patrol_photos"]) == 17
        assert receipt["tutorial"]["stars"] == 0
    if mode in (CHECK, ROAD):
        assert "tutorial" not in receipt


async def test_no_driver_confirmed_means_no_cruising(monkeypatch, tmp_path):
    game = SimpleNamespace(
        ctx=Run(Mock(), FULL, base=tmp_path),
        options=Options.parse({"运行到": FULL}),
        capture_evidence=AsyncMock(),
    )
    monkeypatch.setattr(run, "verify_machine", AsyncMock(return_value=None))
    monkeypatch.setattr(
        flow, "stage_prepare", AsyncMock(return_value={"phone": "active", "party_selection": {}})
    )
    for name in ("stage_flag_and_camp", "stage_set_camp_time", "stage_trigger_wanted", "stealth_and_board"):
        monkeypatch.setattr(flow, name, AsyncMock(return_value={}))
    monkeypatch.setattr(run, "drive_to_doorstep", AsyncMock())
    with pytest.raises(TaskError, match="未确认驾驶位"):
        await run.execute(game)
    run.drive_to_doorstep.assert_not_called()


@pytest.mark.parametrize(
    ("team", "visited", "outcome"),
    [
        (CURRENT, [3], False),
        (SEARCH, [3, 1, 2, 4, 5, 6], True),
        ("第 6 队", [6], True),
    ],
)
async def test_party_search_only_switches_to_verified_slot(monkeypatch, team, visited, outcome):
    options = Options.parse({"编队": team, "出场角色": "2 号位"})
    game = SimpleNamespace(input=AsyncMock(), capture_evidence=AsyncMock(return_value=None))
    observed = []

    async def focus(_, slot):
        observed.append(slot)
        return PartyPanel(slot, slot == 3)

    async def read(_, slot, **kwargs):
        return {"slot": slot, "members": ["角色甲", "残虹" if slot == 6 else "角色乙"]}

    monkeypatch.setattr(flow, "open_party", AsyncMock(return_value=PartyPanel(3, True)))
    monkeypatch.setattr(flow, "focus_preset", focus)
    monkeypatch.setattr(flow, "read_party", read)
    monkeypatch.setattr(flow, "enable_selected", AsyncMock())
    monkeypatch.setattr(flow, "close_party", AsyncMock())
    if outcome:
        party = await flow.verify_canhong_party(game, options)
        assert party["slot"] == 6 and game.police_pickup_member == (2, "残虹")
        flow.enable_selected.assert_awaited_once_with(game, PartyPanel(6, False))
    else:
        with pytest.raises(TaskError, match="未读到"):
            await flow.verify_canhong_party(game, options)
        flow.enable_selected.assert_not_called()
    assert observed == visited
    flow.close_party.assert_awaited_once()


@pytest.mark.parametrize(
    ("details", "can_retry"),
    [
        ({}, False),
        ({"recovery": {"wanted_cleared": True}}, True),
        ({"recovery": {"wanted_cleared": True}, "driver_evidence": "proof.jpg"}, False),
        ({"recovery": {"wanted_cleared": True}, "driver_evidence": None}, False),
        ({"detention": {"released": True, "phone": "locked"}}, False),
        ({"detention": {"released": True, "phone": "active"}}, True),
    ],
)
async def test_retry_only_from_verified_recovery(details, can_retry):
    game = SimpleNamespace(input=AsyncMock())
    error = TaskError("overworld_v2_boarding_failed", "blocked", details=details)
    attempt = AsyncMock(side_effect=[error, {"ok": True}])
    if can_retry:
        assert await flow.pickup_with_retries(game, attempt, 1, AsyncMock()) == {"ok": True}
        assert attempt.await_count == 2
    else:
        with pytest.raises(TaskError):
            await flow.pickup_with_retries(game, attempt, 1, AsyncMock())
        assert attempt.await_count == 1


async def test_board_mode_stops_before_throttle(monkeypatch):
    game = SimpleNamespace(
        input=AsyncMock(),
        options=Options.parse({"运行到": BOARD}),
        frame=AsyncMock(return_value=SimpleNamespace(pixels=np.zeros((1080, 1920, 3), np.uint8))),
        capture_evidence=AsyncMock(),
    )
    monkeypatch.setattr(flow, "police_driver_meter", lambda img: True)
    monkeypatch.setattr(flow, "_brake_to_rest", AsyncMock())
    monkeypatch.setattr(flow, "launch_toward_west", AsyncMock())
    result = await flow._launch_locked_cruiser(game, "test", 0, to_camp=True)
    assert result["boarded"] and "camp_departure" not in result
    flow._brake_to_rest.assert_awaited_once_with(game, "Space")
    flow.launch_toward_west.assert_not_called()
