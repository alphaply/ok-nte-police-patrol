from __future__ import annotations

from .routes import angle_diff_deg


def westbound_pickup(point, heading):
    return (
        0.235 <= point[0] <= 0.325
        and 1.535 <= point[1] <= 1.64
        and abs(angle_diff_deg(265.0, heading)) <= 25.0
    )
