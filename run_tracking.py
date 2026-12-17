"""Plan the deliveries and make the three robots follow the plan.

    python run_tracking.py                  # simulation
    python run_tracking.py --hardware       # the same on the real robots
    python run_tracking.py --mark --hardware    # stops at every place, to tape it on the floor
    python run_tracking.py --set-depot      # only if the tracking system was moved: choose (0, 0)
    python plot_results.py                  # compare simulation and reality

Contents: 1. places  2. plan  3. control law  4. safety checks and control loop  5. commands
The robots first drive to their depots by themselves and wait there. The plan then starts
for all of them together. Logs are runs/*-sim.csv and runs/*-real.csv.
"""

import argparse
import contextlib
import csv
import io
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from bisect import bisect_right
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest import mock

import omnibot_lab
from arena import CALIBRATION_PATH, load_calibration
from omnibot_lab import MAX_SPEED, Omnibot, control_loop
from path_planning import Grid, ReservationTable, path_to_trajectory, space_time_astar

RUNS = Path(__file__).with_name("runs")
PLAN, STATUS = RUNS / "plan.json", RUNS / "status.json"  # read by the live window

# ----------------------------------------------------------------------------
# 1. Places. Coordinates are robot centres in metres; (0, 0) is the depot of robot 3.
# ----------------------------------------------------------------------------

ROBOTS = (9003, 9004, 9005)
DEPOTS = ((0.0, 0.0), (0.0, 0.6), (0.0, 1.2))  # every robot starts and ends at its own
DELIVERIES = [(0.7, 0.9), (1.4, 1.2), (1.0, 0.5), (2.4, 0.2), (2.4, 0.7), (1.9, 0.7)]  # on the 0.1 m grid

FLOOR = (3.0, 2.0)     # m
ROBOT_RADIUS = 0.15    # m, ASSUMED (wheels are 0.13 m from the centre): measure it
POSITION_ERROR = 0.15  # m, worst expected
MARGIN = ROBOT_RADIUS + POSITION_ERROR  # (0, 0) is this far inside the floor corner
DRIVE = (round(FLOOR[0] - 2 * MARGIN, 3), round(FLOOR[1] - 2 * MARGIN, 3))  # 2.4 x 1.4 m


def outside(position):
    """How far [m] a position is beyond the drive area (0 = inside)."""
    return max(0.0, *(max(-p, p - size) for p, size in zip(position, DRIVE)))


def keep_inside(position, velocity):
    """Drop the velocity component that leads out of the drive area."""
    return tuple(0.0 if (p <= 0 and v < 0) or (p >= size and v > 0) else v
                 for p, v, size in zip(position, velocity, DRIVE))


# ----------------------------------------------------------------------------
# 2. The plan: OR-Tools (problem2.py) decides who visits whom, then space-time A*
#    (path_planning.py) finds timed paths. Both are used as they are.
# ----------------------------------------------------------------------------

CAPACITY = 2        # customers per robot
SEPARATION = 0.45   # m between robot centres at all times: 0.15 m free between robots of radius 0.15 m
LOAD, SERVE = 2, 2  # time steps standing still at the depot and at a customer
PLAN_SPEED = 0.10   # m/s, so that a late robot has speed left to catch up (limit 0.15)


class Trajectory:
    """Timed points [t, x, y] with constant velocity in between."""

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


def slow_down(plan, speed=PLAN_SPEED):
    """Stretch the times so that no step is faster than speed, with the same factor for every robot.

    The robots then still meet the same gaps as planned.
    """
    factor = max(path.top_speed() for path in plan.values()) / speed
    if factor < 1 + 1e-6:
        return plan
    return {port: Trajectory([(factor * t, x, y) for t, x, y in path.points]) for port, path in plan.items()}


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


def solve(customers, depots):
    """Return the customers of each robot, in the order of the visits."""
    import problem2

    points, n = [*depots, *customers], len(depots)
    data = {"distance_matrix": [[round(100 * math.dist(a, b)) for b in points] for a in points], "positions": points,
            "num_vehicles": n, "starts": list(range(n)), "ends": list(range(n)),
            "demands": [0] * n + [1] * len(customers), "vehicle_capacities": [CAPACITY] * n}
    with mock.patch.object(problem2, "create_data_model", lambda: data), contextlib.redirect_stdout(io.StringIO()):
        routes = problem2.main()
    return [[tuple(stop) for stop in routes[i].tolist()[1:-1]] for i in range(n)]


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


def plan_together(starts, stops):
    """Collision-free {port: Trajectory}. Robots are planned one after another.

    starts is {port: (x, y)}, stops is {port: [(x, y, steps to stay), ...]}.
    """
    grid = DriveGrid()
    for order in permutations(starts):  # if one order has no solution, try the next
        paths = {}
        for k, port in enumerate(order):
            table = Table(grid, safety_margin=0.0)
            for path in paths.values():
                table.reserve(path)
            for other in order[k + 1:]:  # not planned yet: still at its start
                table.reserve([(*grid.world_to_grid(*starts[other]), 0)])
            paths[port] = plan_robot(grid, starts[port], stops[port], table)
            if paths[port] is None:
                break
        else:
            return slow_down({port: Trajectory([(t, x, y) for x, y, t in path_to_trajectory(grid, paths[port])])
                              for port in starts})
    raise ValueError("no collision-free plan for these places")


def plan_deliveries():
    """Return (plan, customers of each robot). Always the same for the same places."""
    depots, customers = dict(zip(ROBOTS, DEPOTS)), dict(zip(ROBOTS, solve(DELIVERIES, DEPOTS)))
    stops = {port: [(*depots[port], LOAD), *((*c, SERVE) for c in customers[port]), (*depots[port], None)] for port in ROBOTS}
    return plan_together(depots, stops), customers


def save_plan(plan, customers):
    """For the live window and the plots."""
    RUNS.mkdir(exist_ok=True)
    PLAN.write_text(json.dumps({**{port: path.points for port, path in plan.items()}, "customers": customers}), encoding="utf-8")


def load_plan(path):
    """Return (plan, customers) of a file written by save_plan."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    customers = {int(port): [tuple(c) for c in places] for port, places in data.pop("customers").items()}
    return {int(port): Trajectory(points) for port, points in data.items()}, customers


# ----------------------------------------------------------------------------
# 3. The control law
#
#        p = smoothed position
#        v = clip(v_plan + kp * (p_plan - p))
#        v = the closest velocity to this that respects the no-go distance
#
#    The plan already avoids collisions. The no-go rule is only a safety net, for
#    example when a robot gets stuck. It does nothing while all follow the plan.
# ----------------------------------------------------------------------------

@dataclass
class Settings:
    kp: float = 1.0             # 1/s, position error to velocity
    k_yaw: float = 1.0          # 1/s, holds the heading the robot started with
    smoothing: float = 0.2      # share of each new measurement used; 1 = no smoothing
    min_distance: float = 0.40  # m between centres that must never be breached (no-go)
    brake: float = 2.0          # 1/s, closing speed allowed per metre left to the no-go distance


def clip(vx, vy, limit=MAX_SPEED):
    """Limit the speed and keep the direction."""
    speed = math.hypot(vx, vy)
    scale = limit / speed if speed > limit else 1.0
    return vx * scale, vy * scale


def estimate(previous, velocity, measurement, dt, smoothing):
    """Predict from the last velocity, then correct partly toward the measurement.

    This removes jitter. It cannot remove a constant offset of the tracker.
    """
    predicted = [p + v * dt for p, v in zip(previous, velocity)]
    return tuple(p + smoothing * (m - p) for p, m in zip(predicted, measurement))


def track(position, reference, reference_velocity, kp):
    """Planned velocity plus a correction proportional to the position error."""
    return clip(*(v + kp * (r - p)
                  for p, r, v in zip(position, reference, reference_velocity)))


def keep_distance(position, velocity, others, settings):
    """Remove any approach that could breach the no-go distance.

    Two robots may close in at most at brake * (distance - min_distance), half
    each. The allowed speed reaches zero at the no-go distance, and inside it
    the robots must separate. Even if a command stays active for 1 / brake
    seconds because the network stalls, the gap cannot close completely.
    """
    vx, vy = velocity
    for _ in range(5):  # repeat, as correcting for one robot may affect another
        for other in others:
            distance = max(math.dist(position, other), 1e-6)
            nx, ny = (position[0] - other[0]) / distance, (position[1] - other[1]) / distance
            allowed = settings.brake * (distance - settings.min_distance) / 2
            excess = -(vx * nx + vy * ny) - allowed
            if excess > 0:
                vx, vy = vx + excess * nx, vy + excess * ny
    return vx, vy


def keep_inside(position, velocity):
    """Drop the velocity component that leads out of the drive area."""
    return tuple(0.0 if (p <= 0 and v < 0) or (p >= size and v > 0) else v
                 for p, v, size in zip(position, velocity, DRIVE))


def control(position, reference, reference_velocity, others, settings):
    """Return the desired arena-frame (vx, vy) in m/s."""
    wanted = keep_inside(position, track(position, reference, reference_velocity, settings.kp))
    # The no-go rule comes last, so nothing can overrule it.
    return clip(*keep_distance(position, wanted, others, settings))


# ----------------------------------------------------------------------------
# 4. Safety checks and control loop
# ----------------------------------------------------------------------------

PERIOD = 0.1            # s, 10 Hz
SIMULATION_SPEED = 3.0  # times faster than real; real robots always run in real time
START_TOLERANCE = 0.06  # m
READY_TIME = 2.0        # s all robots wait at their start points before the plan starts
START_TIMEOUT = 60.0    # s
SETTLE = 3.0            # s held at the end of the plan
MAX_ERROR = 0.30        # m from the plan: stop every robot, the plan is no longer safe
MAX_OUTSIDE = 0.20      # m beyond the drive area before giving up
FROZEN_TIME = 1.0       # s with an identical pose while driving: tracking lost
MAX_JUMP = 0.30         # m from the predicted position; larger is a tracker glitch
LOST_TIME = 1.0         # s of glitches in a row: tracking lost
FIRST_READINGS = 10     # taken standing still; their median is the first position
CONTACT = 0.32          # m between centres: too close, stop every robot

# x, y is what the robot reports: the true position in simulation, the tracker
# on hardware. x_est, y_est is the smoothed position the controller used.
Row = namedtuple("Row", "phase t port x y yaw x_est y_est x_ref y_ref vx vy dt")


_file_lock, _write_pose = threading.Lock(), omnibot_lab._record_pose


def _record_pose(*sample):
    """The lab code writes all poses to one file. With robots read at once, one may write at a time."""
    with _file_lock:
        _write_pose(*sample)


omnibot_lab._record_pose = _record_pose


def together(pool, actions):
    """Run one action per robot at the same time. Every robot has its own connection."""
    running = [pool.submit(*action) for action in actions]
    wait(running)  # all of them, so nothing is still sending when the robots are stopped
    return [action.result() for action in running]  # raises if a robot did not answer


class TimedPlan:
    """Follow a timed plan: first drive to the start points, then start the clock."""

    def __init__(self, plan):
        self.plan, self.ports = plan, list(plan)
        self.phase, self.t, self.waited, self.ready, self.first_error = "start", 0.0, 0.0, 0.0, {}
        self.end = max(path.duration for path in plan.values()) + SETTLE
        self.time_limit = START_TIMEOUT + self.end + 10

    def step(self, dt, positions):
        """Return (phase, time, {port: (target, velocity)}) or a reason to end."""
        if self.phase == "start":
            self.waited += dt
            error = {port: math.dist(positions[port], path.sample(0)[0]) for port, path in self.plan.items()}
            self.first_error = self.first_error or error
            for port in self.ports:
                if error[port] > self.first_error[port] + 0.5:
                    return f"{port}: moves away from its start point"
            self.ready = self.ready + dt if max(error.values()) < START_TOLERANCE else 0.0
            if self.ready > READY_TIME:
                self.phase = "track"
                print("all robots are at their start points, the plan starts now", flush=True)
            elif self.waited > START_TIMEOUT:
                return "robots did not reach their start points in time"
        else:
            self.t += dt
            if self.t > self.end:
                return "finished"
        targets = {}
        for port, path in self.plan.items():
            target, velocity = path.sample(self.t)
            targets[port] = (target, velocity if self.phase == "track" else (0.0, 0.0))
        return self.phase, self.t, targets


def run(plan, settings, simulate=True, watch=None):
    """Return (log rows, reason the run ended). Any problem stops all robots.

    plan is {port: Trajectory}. watch(phase, t, targets, positions) is called
    every cycle, for the live view.
    """
    guide = TimedPlan(plan)
    ports, rows = guide.ports, []
    heading, position, last_pose, allowed_outside = {}, {}, {}, {}
    velocity = dict.fromkeys(ports, (0.0, 0.0))
    frozen, lost = dict.fromkeys(ports, 0.0), dict.fromkeys(ports, 0.0)
    first = {port: [] for port in ports}

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(len(ports)))
        robots = {}
        # Stop all robots at once: one that does not answer must not delay stopping the others.
        stack.callback(lambda: together(pool, [(robot.__exit__, None, None, None) for robot in robots.values()]))
        for port in ports:
            robots[port] = Omnibot(port, simulate=simulate).__enter__()
        if simulate:  # the lab simulator would start some robots outside this arena
            for port, robot in robots.items():
                robot._pose = (*plan[port].sample(0)[0], 0.0)
        # A single loop: Ctrl+C ends control_loop, and a second loop would start moving again.
        for dt in control_loop(period=PERIOD, duration=guide.time_limit):
            # Read every pose first so all robots act on the same moment.
            poses = dict(zip(ports, together(pool, [(robots[port].pose,) for port in ports])))
            for port, (x, y, yaw) in poses.items():
                # The server repeats its last pose without saying that tracking is lost.
                driving = math.hypot(*velocity[port]) > 0.03
                same = driving and poses[port] == last_pose.get(port)
                frozen[port] = frozen[port] + dt if same else 0.0
                if frozen[port] > FROZEN_TIME:
                    return rows, f"{port}: pose frozen while driving, tracking lost?"
                measured = x, y
                if port not in position:
                    first[port].append(measured)
                    if len(first[port]) < FIRST_READINGS:
                        continue
                    measured = tuple(map(median, zip(*first[port])))
                    position[port], heading[port] = measured, yaw
                    # A robot may be put down outside, but it must not go further out.
                    allowed_outside[port] = max(MAX_OUTSIDE, outside(measured) + 0.1)
                predicted = estimate(position[port], velocity[port], measured, dt, 0.0)
                glitch = math.dist(predicted, measured) > MAX_JUMP
                lost[port] = lost[port] + dt if glitch else 0.0
                if lost[port] > LOST_TIME:
                    return rows, f"{port}: position keeps jumping, tracking lost?"
                position[port] = predicted if glitch else estimate(
                    position[port], velocity[port], measured, dt, settings.smoothing)
                if outside(position[port]) > allowed_outside[port]:
                    return rows, f"{port}: left the drive area"
            last_pose = poses
            if len(position) < len(ports):
                continue  # still collecting the first readings, wheels at zero
            for a, b in combinations(position, 2):
                if math.dist(position[a], position[b]) < CONTACT:
                    return rows, f"{a} and {b} are only {math.dist(position[a], position[b]):.2f} m apart"

            step = guide.step(dt, position)
            if isinstance(step, str):
                return rows, step
            phase, t, targets = step
            commands = {}
            for port, (reference, planned) in targets.items():
                error = math.dist(position[port], reference)
                if phase == "track" and error > MAX_ERROR:
                    return rows, f"{port}: {error:.2f} m from where it should be"
                others = [p for other, p in position.items() if other != port]
                commands[port] = control(position[port], reference, planned, others, settings)
                rows.append(Row(phase, round(t, 3), port, *poses[port], *position[port],
                                *reference, *commands[port], dt))
            velocity = commands
            if watch:
                watch(phase, t, targets, position)
            moves = []
            for port, (vx, vy) in commands.items():
                turn = math.remainder(heading[port] - poses[port][2], math.tau)
                moves.append((robots[port].set_velocity, vx, vy, settings.k_yaw * turn))
            together(pool, moves)
    return rows, "stopped by user, or out of time"


def errors(rows, port):
    """Distance from the plan for each tracking sample."""
    return [math.dist((r.x_est, r.y_est), (r.x_ref, r.y_ref))
            for r in rows if r.phase == "track" and r.port == port]


def summarize(rows):
    ports = sorted({row.port for row in rows})
    for port in ports:
        e = errors(rows, port)
        if not e:
            print("the plan never started")
            return
        rms = math.sqrt(sum(v * v for v in e) / len(e))
        print(f"{port}: error rms {100 * rms:.1f} cm, max {100 * max(e):.1f} cm, final {100 * e[-1]:.1f} cm")
    cycles = [rows[i:i + len(ports)] for i in range(0, len(rows), len(ports))]
    gaps = [math.dist((a.x_est, a.y_est), (b.x_est, b.y_est))
            for c in cycles if c[0].phase == "track" for a, b in combinations(c, 2)]
    if gaps:
        print(f"closest two robots came (centre to centre): {min(gaps):.2f} m")
    print(f"loop time: mean {1000 * sum(c[0].dt for c in cycles) / len(cycles):.0f} ms, "
          f"max {1000 * max(c[0].dt for c in cycles):.0f} ms (target {1000 * PERIOD:.0f})")


def write_status(phase, t, targets, positions):
    """For the live window. A problem here must never disturb the control loop."""
    status = {port: {"phase": phase, "t": t, "target": target, "position": positions[port]}
              for port, (target, _) in targets.items()}
    try:
        STATUS.parent.mkdir(exist_ok=True)
        new = STATUS.with_suffix(".new")
        new.write_text(json.dumps(status), encoding="utf-8")
        new.replace(STATUS)  # at once, so the window never reads half a file
    except OSError:
        pass


def speed_up(factor):
    """Simulation only: give the lab simulator a faster clock. Real robots always use the real one."""
    omnibot_lab.time = SimpleNamespace(time=time.time, monotonic=lambda: factor * time.monotonic(),
                                       sleep=lambda seconds: time.sleep(seconds / factor))


def check_calibration():
    """Hardware plans only make sense in a calibrated arena of the right size."""
    calibration = load_calibration()
    if calibration is None:
        raise ValueError("no arena calibration. Run with --set-depot first")
    (_, _), (length, _), (_, _), (_, width) = calibration.outline
    if abs(length - DRIVE[0]) > 0.3 or abs(width - DRIVE[1]) > 0.3:
        raise ValueError(f"the calibrated area is {length:.2f} x {width:.2f} m, but this program "
                         f"expects {DRIVE[0]} x {DRIVE[1]} m")


# ----------------------------------------------------------------------------
# 5. Commands
# ----------------------------------------------------------------------------

def deliver(hardware):
    """Run the deliveries, with a live window, a log and a plot."""
    plan, customers = plan_deliveries()
    for warning in check_plan(plan, Settings().min_distance):
        print("warning:", warning)
    save_plan(plan, customers)
    if hardware:
        input(f"Robots {sorted(plan)} will drive to their depots and then follow the plan. Clear the floor, press Enter. ")
    plots = [sys.executable, str(Path(__file__).with_name("plot_results.py"))]
    # A separate process, so drawing never delays control.
    subprocess.Popen([*plots, "--live", str(time.time()), "real" if hardware else "sim"])
    rows, reason = run(plan, Settings(), simulate=not hardware, watch=write_status)
    print(reason)
    if rows:
        summarize(rows)
        log = RUNS / time.strftime(f"%Y%m%d-%H%M%S-{'real' if hardware else 'sim'}.csv")
        with log.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows([Row._fields, *rows])
        shutil.copyfile(PLAN, log.with_suffix(".json"))
        print("log:", log)
        subprocess.Popen([*plots, str(log)])


def wait_for_enter(text):
    """Keys pressed while the robots were driving do not count, so no stop is skipped by accident."""
    if sys.stdin.isatty():
        try:
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getwch()
        except ImportError:  # not Windows
            import termios
            termios.tcflush(sys.stdin, termios.TCIFLUSH)
    input(text)


def mark(hardware):
    """Three stops to tape the floor: all robots at their depots, first customers, second customers.

    At each stop the robots are disconnected, so their wheels are off.
    """
    _, customers = plan_deliveries()
    stops = [("START", dict(zip(ROBOTS, DEPOTS))),
             *((f"CUSTOMER {k + 1}", {port: customers[port][k] for port in ROBOTS}) for k in range(CAPACITY))]
    places = [place for _, place in stops]
    drives = [{port: Trajectory([(0, *xy)]) for port, xy in places[0].items()},  # only to the depots
              *(plan_together(start, {port: [(*goal[port], None)] for port in ROBOTS})
                for start, goal in zip(places, [*places[1:], places[0]]))]
    wait_for_enter("The robots will drive to their depots. Clear the floor, press Enter. ")
    for number, drive in enumerate(drives):
        reason = run(drive, Settings(), simulate=not hardware)[1]
        if reason != "finished":
            raise ValueError(reason)
        if number < len(stops):
            name, place = stops[number]
            print(f"\nSTOP {number + 1} of {len(stops)}: {name}. Wheels are off, tape these places:")
            for port, (x, y) in sorted(place.items()):
                print(f"    under robot {port % 100}: ({x:.2f}, {y:.2f})")
            wait_for_enter("Leave the floor, then press Enter. ")
    print("done, all robots are back at their depots")


def corners_from(depot, ahead):
    """Tracker coordinates of the drive-area corners."""
    distance = math.dist(depot, ahead)
    if distance < 0.8:  # a short baseline makes the x direction inaccurate
        raise ValueError(f"the two positions are only {distance:.2f} m apart, need 0.8 m")
    ux, uy = (ahead[0] - depot[0]) / distance, (ahead[1] - depot[1]) / distance
    length, width = DRIVE

    def point(x, y):
        return depot[0] + x * ux - y * uy, depot[1] + x * uy + y * ux

    return {"origin": point(0, 0), "x_corner": point(length, 0),
            "opposite": point(length, width), "y_corner": point(0, width)}


def measure(robot, prompt, count=50, interval=0.1):
    input(prompt + " Let go of it, then press Enter. ")
    print("Keep it still for about 6 seconds.", flush=True)
    readings = []
    for _ in range(count):
        time.sleep(interval)
        readings.append(robot.tracker_pose()[:2])
    # Single readings may jump by POSITION_ERROR. The median ignores such jumps.
    centre = tuple(map(median, zip(*readings)))
    errors = sorted(math.dist(centre, reading) for reading in readings)
    print(f"  tracker ({centre[0]:.3f}, {centre[1]:.3f}) m, jitter typically "
          f"{100 * median(errors):.1f} cm, at most {100 * errors[-1]:.1f} cm")
    if median(errors) > POSITION_ERROR:
        raise ValueError("most readings are more than 15 cm off. Was the robot still moving?")
    return centre, readings


def set_depot():
    """Choose where (0, 0) is by placing robot 3 by hand twice. Nothing drives."""
    from calibrate_arena import save_calibration

    with Omnibot(ROBOTS[0], simulate=False, use_calibration=False) as robot:
        depot, first = measure(robot, "1/2: Put robot 3 where you want its depot (0, 0).")
        ahead, second = measure(robot, "2/2: Carry it 1 to 2 m straight along the long side, away from the depots.")
    save_calibration(corners_from(depot, ahead), {"depot": first, "ahead": second}, CALIBRATION_PATH)
    print(f"Saved. The second position is {math.dist(depot, ahead):.2f} m from the depot; "
          "check that with a tape measure if you can.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hardware", action="store_true", help="drive the real robots instead of a simulation")
    parser.add_argument("--mark", action="store_true", help="stop at every place until Enter, to tape it on the floor")
    parser.add_argument("--set-depot", action="store_true", help="choose (0, 0) by placing robot 3 by hand")
    args = parser.parse_args()
    try:
        if args.set_depot:
            set_depot()
            return
        if args.hardware:
            check_calibration()
        else:
            speed_up(SIMULATION_SPEED)
        mark(args.hardware) if args.mark else deliver(args.hardware)
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "\nstopped\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
