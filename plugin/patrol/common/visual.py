import re
import unicodedata
from dataclasses import dataclass, field

Region = tuple[float, float, float, float]
FULL: Region = (0, 0, 1, 0.98)  # Exclude the bottom game UID from normal OCR.


def normalized_text(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))


@dataclass(frozen=True)
class TextHit:
    text: str
    score: float
    x: float
    y: float
    width: float
    height: float


def pixel_roi(region: Region, frame_width: int, frame_height: int) -> tuple[int, int, int, int]:
    x, y, width, height = region
    return int(x * frame_width), int(y * frame_height), int(width * frame_width), int(height * frame_height)


@dataclass
class GameFrame:
    pixels: object
    data: bytes
    width: int
    height: int
    captured_at: float
    regions: dict[Region, list[TextHit]] = field(default_factory=dict)
    video_frames: int | None = None

    def reuse_regions(self, previous: "GameFrame"):
        if (self.width, self.height) != (previous.width, previous.height):
            return
        for region, hits in previous.regions.items():
            x, y, width, height = pixel_roi(region, self.width, self.height)
            crop = (slice(y, y + height), slice(x, x + width))
            if (self.pixels[crop] == previous.pixels[crop]).all():
                self.regions[region] = hits
