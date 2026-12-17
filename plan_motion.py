"""From customers to timed paths: routing solver -> space-time A* -> plans/motion.json.

    python plan_motion.py --robots 9003 9004 9005
    python run_tracking.py plans/motion.json --show --plot

Every robot has its own depot, where it starts. In each trip it visits two customers
and returns there. The customers are always the same (DELIVERIES, taped on the floor);
only --seed N draws others. problem2.py (OR-Tools) decides who visits whom and
path_planning.py plans the paths, both used as they are. Only these are ours: the
customers, the depots, a grid that covers just the drive area, and SEPARATION (the
planner's own 0.28 m leaves no room for position errors).
"""

import argparse
import contextlib
import io
import json
import math
import random
from itertools import permutations
from pathlib import Path
from unittest import mock

import problem2
from path_planning import TIME_STEP, Grid, ReservationTable, path_to_trajectory, space_time_astar
from workspace import CUSTOMERS, DRIVE, STARTS, outside

SEPARATION = 0.45   # m between robot centres at all times: 0.15 m free between robots of radius 0.15 m
LOAD, SERVE = 2, 2  # time steps standing still at the depot and at a customer
CAPACITY = 2        # customers per trip
DELIVERIES = [(0.7, 0.9), (1.4, 1.2), (1.0, 0.5), (2.4, 0.2), (2.4, 0.7), (1.9, 0.7)]  # fixed, two per robot


def solve(customers, depots):
    """Return one trip (customers in order) per robot."""
    points, n = [*depots, *customers], len(depots)
    data = {"distance_matrix": [[round(100 * math.dist(a, b)) for b in points] for a in points], "positions": points,
            "num_vehicles": n, "starts": list(range(n)), "ends": list(range(n)),
            "demands": [0] * n + [1] * len(customers), "vehicle_capacities": [CAPACITY] * n}
    with mock.patch.object(problem2, "create_data_model", lambda: data), contextlib.redirect_stdout(io.StringIO()):
        routes = problem2.main()
    return [[tuple(stop) for stop in routes[i].tolist()[1:-1]] for i in range(n)]


def solve_mission(ports, trips, rng):
    """New random customers for every trip: {port: [[customer, customer], ...]}."""
    mission = {port: [] for port in ports}
    for _ in range(trips):
        customers = rng.sample(CUSTOMERS, CAPACITY * len(ports))
        for port, trip in zip(ports, solve(customers, STARTS[:len(ports)])):
            mission[port].append(trip)
    return mission


class DriveGrid(Grid):
    """The planner's grid on the drive area, with cell (0, 0) on the depot."""

    def __init__(self):
        super().__init__(robot_radius=SEPARATION / 2)
        self.nx, self.ny = (round(size / self.resolution) + 1 for size in DRIVE)

    def grid_to_world(self, i, j):
        return round(i * self.resolution, 3), round(j * self.resolution, 3)

    def world_to_grid(self, x, y):
        return round(x / self.resolution), round(y / self.resolution)

    def is_valid_position(self, i, j):
        return 0 <= i < self.nx and 0 <= j < self.ny


class Table(ReservationTable):
    """Also answers whether a robot can stay for a few steps, not only for good."""
    stay = None

    def can_hold(self, state):
        if self.stay is None:
            return super().can_hold(state)
        i, j, t = state
        return all(self.is_move_safe((i, j, t + k), (i, j, t + k + 1)) for k in range(self.stay))


def plan_robot(grid, start, stops, table):
    """Path through all stops [(x, y, steps to stay)]; None stays for good."""
    path = [(*grid.world_to_grid(*start), 0)]
    for x, y, table.stay in stops:
        i, j, t = path[-1]
        leg = space_time_astar(grid, (i, j), grid.world_to_grid(x, y), start_time=t, reservations=table)
        if leg is None:
            return None
        path += leg[1:]
        i, j, t = path[-1]
        path += [(i, j, t + k + 1) for k in range(table.stay or 0)]
    return path


def plan(mission):
    """Return {port: [(t, x, y), ...]}. Robots are planned one after another."""
    grid = DriveGrid()
    for trips in mission.values():
        for c in (c for trip in trips for c in trip):
            if outside(c) or math.dist(grid.grid_to_world(*grid.world_to_grid(*c)), c) > 1e-6:
                raise ValueError(f"customer {c} is not on the 0.1 m grid inside the drive area")
    depots = dict(zip(mission, STARTS))
    for order in permutations(mission):  # if one order has no solution, try the next
        paths = {}
        for k, port in enumerate(order):
            table = Table(grid, safety_margin=0.0)
            for path in paths.values():
                table.reserve(path)
            for other in order[k + 1:]:  # not planned yet: still at its depot
                table.reserve([(*grid.world_to_grid(*depots[other]), 0)])
            stops = []
            for trip in mission[port]:
                stops += [(*depots[port], LOAD), *((*c, SERVE) for c in trip)]
            paths[port] = plan_robot(grid, depots[port], [*stops, (*depots[port], None)], table)
            if paths[port] is None:
                break
        else:
            return {port: [(t, x, y) for x, y, t in path_to_trajectory(grid, paths[port])] for port in mission}
    raise ValueError("no collision-free plan for these customers")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robots", type=int, nargs="+", default=[9003, 9004, 9005])
    parser.add_argument("--trips", type=int, default=1, help="per robot (default 1)")
    parser.add_argument("--seed", type=int, help="draw random customers instead of the fixed ones")
    parser.add_argument("--output", default="plans/motion.json")
    args = parser.parse_args()
    if len(args.robots) > len(STARTS):
        parser.error(f"at most {len(STARTS)} robots")
    print("planning ...", flush=True)
    rng = random.Random(args.seed)
    for _ in range(20):
        if args.seed is None:
            count = len(args.robots)
            trips = solve(DELIVERIES[:CAPACITY * count], STARTS[:count])
            mission = {port: [trip] * args.trips for port, trip in zip(args.robots, trips)}
        else:
            mission = solve_mission(args.robots, args.trips, rng)
        try:
            paths = plan(mission)
            break
        except ValueError as error:
            print(f"  {error}", flush=True)
            if args.seed is None:
                parser.exit(1)
    else:
        parser.exit(1, "gave up\n")
    customers = {port: [c for trip in trips for c in trip] for port, trips in mission.items()}
    Path(args.output).write_text(json.dumps({**paths, "customers": customers}), encoding="utf-8")
    for port, path in paths.items():
        print(f"  {port}  starts at {path[0][1:]}, visits " + ", ".join(map(str, customers[port]))
              + f", done after {path[-1][0]:.0f} s")
    print("saved", args.output)


if __name__ == "__main__":
    main()
