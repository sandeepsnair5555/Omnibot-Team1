"""Timed paths: the hand-over format between motion planning and tracking.

A plan is a JSON file with one list of [t, x, y] points per robot port, in
seconds and metres, in the arena (global) frame:

    {"9003": [[0, 0.0, 0.0], [6, 0.6, 0.0]], "9004": [[0, 0.0, 0.6], ...]}

Motion between points has constant velocity. For an optimized speed profile,
the planner only needs to give more closely spaced points.
"""

import json
import math
from bisect import bisect_right
from itertools import combinations
from pathlib import Path

from omnibot_lab import MAX_SPEED
from workspace import DRIVE, outside


class Trajectory:
    def __init__(self, points):
        self.points = [tuple(map(float, point)) for point in points]
        if not self.points or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in self.points):
            raise ValueError("a trajectory needs finite [t, x, y] points")
        self.times = [p[0] for p in self.points]
        if self.times[0] != 0:
            raise ValueError("a trajectory must start at t = 0")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("trajectory times must increase")
        self.duration = self.times[-1]

    def sample(self, t):
        """Return the desired (x, y), (vx, vy). Stands still after the last point."""
        if t >= self.duration:
            return self.points[-1][1:], (0.0, 0.0)
        i = bisect_right(self.times, max(t, 0.0)) - 1
        (t0, x0, y0), (t1, x1, y1) = self.points[i], self.points[i + 1]
        vx, vy = (x1 - x0) / (t1 - t0), (y1 - y0) / (t1 - t0)
        dt = max(t, 0.0) - t0
        return (x0 + vx * dt, y0 + vy * dt), (vx, vy)

    def top_speed(self):
        return max((math.dist(a[1:], b[1:]) / (b[0] - a[0])
                    for a, b in zip(self.points, self.points[1:])), default=0.0)


def from_waypoints(waypoints, speed=0.10, stops=(), wait=2.0):
    """Constant-speed [t, x, y] points through (x, y) waypoints.

    The robot waits at every waypoint that is also listed in stops.
    """
    points = [(0.0, *waypoints[0])]
    for a, b in zip(waypoints, waypoints[1:]):
        if math.dist(a, b) > 0:
            points.append((points[-1][0] + math.dist(a, b) / speed, *b))
            if b in stops:
                points.append((points[-1][0] + wait, *b))
    return points


def save_plan(plan, path):
    """Write {port: [[t, x, y], ...]} for run_tracking.py."""
    Path(path).write_text(json.dumps({str(port): points for port, points in plan.items()}),
                          encoding="utf-8")


def load_customers(path):
    """The customers of each robot, only for drawing."""
    customers = json.loads(Path(path).read_text(encoding="utf-8")).get("customers", {})
    return {int(port): places for port, places in customers.items()}


def load_plan(path, port=None):
    """Read a plan. With port, give a one-robot plan to that robot instead."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    plan.pop("customers", None)
    if not plan:
        raise ValueError("the plan has no robots")
    if port is not None:
        if len(plan) != 1:
            raise ValueError("--port only works with a one-robot plan")
        plan = {port: next(iter(plan.values()))}
    return {int(port): Trajectory(points) for port, points in plan.items()}


def slow_down(plan, speed):
    """Stretch the times so that no step is faster than speed. Return (plan, factor).

    Every robot gets the same factor, so they still meet the same gaps as planned.
    """
    factor = max(1.0, max(path.top_speed() for path in plan.values()) / speed)
    if factor < 1 + 1e-6:
        return plan, 1.0
    return {port: Trajectory([(factor * t, x, y) for t, x, y in path.points]) for port, path in plan.items()}, factor


def check_plan(plan, distance):
    """Raise on an impossible plan; return warnings for a doubtful one."""
    warnings = []
    for port, path in plan.items():
        if any(outside(point[1:]) > 1e-6 for point in path.points):
            raise ValueError(f"{port}: plan leaves the drive area, x 0 to {DRIVE[0]}, y 0 to {DRIVE[1]} m")
        if path.top_speed() > MAX_SPEED + 1e-6:
            raise ValueError(f"{port}: plan needs {path.top_speed():.2f} m/s, limit is {MAX_SPEED}")
        if path.top_speed() > 0.8 * MAX_SPEED:
            warnings.append(f"{port}: {path.top_speed():.2f} m/s leaves little speed to catch up")
    end = max(path.duration for path in plan.values())
    for a, b in combinations(plan, 2):
        def gap(t):
            return math.dist(plan[a].sample(t)[0], plan[b].sample(t)[0])
        if gap(0) < distance - 1e-6:
            raise ValueError(f"{a} and {b} start {gap(0):.2f} m apart, less than {distance} m. "
                             "Give each robot its own depot.")
        closest, when = min((gap(0.1 * k), 0.1 * k) for k in range(int(end / 0.1) + 2))
        if closest < distance - 1e-6:
            warnings.append(f"{a} and {b} are planned {closest:.2f} m apart at t = {when:.1f} s; "
                            "too close, the safety rule will hold them back")
    return warnings
