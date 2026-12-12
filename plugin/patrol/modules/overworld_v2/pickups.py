import asyncio
from contextlib import asynccontextmanager, suppress

from ..overworld.overworld_combat import PICKUPS, read_pickup_rows
from ..overworld.overworld_progress import LootFeed


class PatrolPickups:
    def __init__(self, current, read_pixels):
        self.read_pixels = read_pixels
        current.setdefault("materials", {})
        current.setdefault("unread", [])
        # A new departure cannot be a continuation of the previous HUD.
        current["feed"] = []
        self.feed = LootFeed(current)
        self.last_receipt_at = float("-inf")
        self.previous_names = set()
        self.map_hidden_since = None

    async def observe(self, crop, captured_at, *, map_visible=False):
        # The map covers the notification list. It can return without its
        # heading, with the same old rows and a new material at the bottom.
        if map_visible:
            if self.map_hidden_since is None:
                self.map_hidden_since = captured_at
            return []
        if self.map_hidden_since is not None:
            self.last_receipt_at += captured_at - self.map_hidden_since
            self.map_hidden_since = None
        rows = await read_pickup_rows(crop, captured_at, self.last_receipt_at, self.read_pixels)
        if rows is None:
            return []
        starts_at_top = True
        if rows:
            self.last_receipt_at = captured_at
            names = {name for name, _ in rows}
            starts_at_top = rows[0][0] in self.previous_names
            confirmed = [row for row in rows if row[0] in self.previous_names]
            self.previous_names = names
            if not confirmed:
                return []
            rows = confirmed
        else:
            self.previous_names.clear()
        self.feed.observe(rows, verified=bool(rows), starts_at_top=starts_at_top)
        return self.feed.added


@asynccontextmanager
async def collect_patrol_pickups(game, current):
    if not game.options.pickups:
        yield
        return
    x, y, w, h = PICKUPS
    reader = PatrolPickups(current, game.read_pickups)
    ctx = game.ctx

    async def sample():
        try:
            while True:
                tiles = game.current
                if tiles is not None:
                    crop = tiles.pixels[y : y + h, x : x + w]
                    added = await reader.observe(
                        crop, tiles.captured_at, map_visible=getattr(game, "vehicle_map_visible", False)
                    )
                    if added:
                        evidence = None
                        for name, quantity in added:
                            current.setdefault("receipts", []).append(
                                {
                                    "name": name,
                                    "quantity": quantity,
                                    "run_id": ctx.run_id,
                                    "completed_legs": len(current.get("visited_legs", [])),
                                    "evidence": evidence,
                                }
                            )
                        ctx.log("警车巡场实收：" + "、".join(f"{n} × {v}" for n, v in added))
                await asyncio.sleep(0.55)
        except Exception as exc:
            current["pickup_observation_error"] = type(exc).__name__
            ctx.log(f"本次素材记录中断（{type(exc).__name__}），已读数量保留")

    current.pop("pickup_observation_error", None)
    task = asyncio.create_task(sample())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
