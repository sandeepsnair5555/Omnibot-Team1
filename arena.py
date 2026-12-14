"""Shared workspace coordinates for the robot controller and live plot."""

import hashlib
import json
import math
from pathlib import Path

CALIBRATION_PATH = Path(__file__).with_name("arena_calibration.json")
CORNER_NAMES = ("origin", "x_corner", "opposite", "y_corner")


def rotate(x, y, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c * x - s * y, s * x + c * y


class ArenaCalibration:
    def __init__(self, corners):
        points = tuple(tuple(map(float, corners[name])) for name in CORNER_NAMES)
        if any(len(point) != 2 or not all(map(math.isfinite, point)) for point in points):
            raise ValueError("each corner must contain two finite coordinates")
        edges = tuple(
            (b[0] - a[0], b[1] - a[1])
            for a, b in zip(points, points[1:] + points[:1])
        )
        for (ax, ay), (bx, by) in zip(edges, edges[1:] + edges[:1]):
            if ax * by - ay * bx <= 0:
                raise ValueError("mark four distinct convex corners in counterclockwise order")
        self.origin = points[0]
        self.bearing = math.atan2(edges[0][1], edges[0][0])
        self.outline = tuple(self.position(x, y) for x, y in points)
        # Keep pose logs from earlier calibrations out of the current plot.
        self.frame_id = hashlib.sha256(repr(points).encode("ascii")).hexdigest()[:16]

    def position(self, x, y):
        origin_x, origin_y = self.origin
        return rotate(x - origin_x, y - origin_y, -self.bearing)


def load_calibration():
    try:
        contents = CALIBRATION_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        return ArenaCalibration(json.loads(contents)["corners"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{CALIBRATION_PATH}: {error}") from error
