from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass

from ..overworld.overworld_navigation import reference
from .routes import Point, angle_diff_deg, bearing_deg, distance
from .vehicle_control import _brake_to_rest
from .vision import cruiser_speed_band, patrol_speed_kmh

PATROL_BRAKE_BANDS = ("10-19", "20+")  # Narrow passages keep the lower speed cap.
PATROL_ROAD_MIN_KMH = 5
PATROL_ROAD_MAX_KMH = 15
PATROL_SPEED_CHECK_SEC = 0.16
SOUTHEAST_BRIDGE_LEFT_CLEARANCE = 0.0035


def _bridge_line(position, heading, start, end):
    """Measure the line the cruiser would follow with its steering released."""
    length = distance(start, end)
    dx, dy = ((b - a) / length for a, b in zip(start, end))
    x, y = (a - b for a, b in zip(position, start))
    along = x * dx + y * dy
    lateral = -x * dy + y * dx
    yaw_error = angle_diff_deg(heading, bearing_deg(start, end))
    exit_offset = lateral + max(0.0, length - along) * math.tan(math.radians(yaw_error))
    return along, lateral, yaw_error, exit_offset


@dataclass(frozen=True)
class CruiseResult:
    leg_index: int
    from_name: str
    to_name: str
    terrain: str
    position: Point
    pulses: int
    stuck_recoveries: int
    completed: bool
    bridge_events: tuple = ()
    heading: float | None = None
    speed_samples: tuple[tuple[str, int], ...] = ()
    stopped_map_verified: bool = False


async def _patrol_speed_wait(
    game, seconds, *, brake_bands=PATROL_BRAKE_BANDS, speed_samples=None, road_speed=False
):
    """Interrupt extended driving as soon as the dashboard leaves crawl speed."""
    try:
        # Capturing the speedometer is part of the holding time.
        async with asyncio.timeout(seconds):
            while seconds >= PATROL_SPEED_CHECK_SEC:
                await asyncio.sleep(PATROL_SPEED_CHECK_SEC)
                seconds -= PATROL_SPEED_CHECK_SEC
                pixels = reference(await game.frame(fresh=True))
                speed = cruiser_speed_band(pixels)
                if speed_samples is not None:
                    speed_samples[speed] = speed_samples.get(speed, 0) + 1
                if speed not in brake_bands:
                    continue
                kmh = patrol_speed_kmh(pixels, speed)
                if kmh is not None and (
                    speed == "1-9"
                    and kmh < PATROL_ROAD_MIN_KMH
                    or road_speed
                    and speed == "10-19"
                    and kmh <= PATROL_ROAD_MAX_KMH
                ):
                    continue
                game.gate_speed_band = speed
                return False
            await asyncio.sleep(seconds)
    except TimeoutError:
        pass
    return True


async def recover_from_stuck(
    game,
    attempt: int,
    *,
    at_entry: bool = False,
    turn_error: float = 0.0,
    reverse_sec: float = 0.45,
    steer_while_reversing: bool = False,
) -> None:
    """Release throttle, short reverse (`S`), and offset steering to clear rock obstacles."""
    ctl = game.input
    await ctl.release()
    game.last_parked_world_map = None
    if at_entry:
        reverse_sec = min(reverse_sec, 0.65 if abs(turn_error) >= 45 else 0.15)
    steer_key = ("a" if turn_error > 0 else "d") if abs(turn_error) > 10 else None
    steer_seconds = reverse_sec if steer_while_reversing else reverse_sec * 0.4
    await ctl.key_down("s")
    try:
        if steer_key is None:
            await _patrol_speed_wait(game, reverse_sec)
        elif await _patrol_speed_wait(game, reverse_sec - steer_seconds):
            await ctl.key_down(steer_key)
            try:
                await _patrol_speed_wait(game, steer_seconds)
            finally:
                await ctl.key_up(steer_key)
    finally:
        await ctl.key_up("s")
    await _brake_to_rest(game, "Space")
    game.ctx.log(
        f"营内脱困，倒车最多 {reverse_sec:.2f} 秒，方向 {steer_key.upper() if steer_key else '直退'}，已执行制动"
    )
