"""Crop the same native screenshot for all driving instruments."""

from dataclasses import dataclass

import cv2

TILES = {"health": (805, 1003, 315, 27)}


@dataclass(frozen=True)
class Tiles:
    frame: object
    layout: dict

    @property
    def captured_at(self):
        return self.frame.captured_at

    @property
    def pixels(self):
        return self.frame.pixels

    def tile(self, name):
        x, y, w, h, *size = self.layout[name]
        crop = self.pixels[y : y + h, x : x + w]
        return cv2.resize(crop, tuple(size)) if size else crop


class VideoTileSource:
    def __init__(self, game, *, capture_key=None):
        self.game = game
        self.layout = TILES.copy()

    def set_extra_regions(self, regions, *, include_combat=True):
        self.layout = {**(TILES if include_combat else {}), **regions}

    async def capture(self):
        frame = await self.game.frame(fresh=True)
        return Tiles(frame, self.layout)

    async def close(self):
        self.layout.clear()
