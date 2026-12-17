"""Make the robots follow timed paths [t, x, y]: first simulated, then for real.

    python plan_motion.py                                          # the plan, always the same customers
    python run_tracking.py plans/motion.json --show               # perfect simulation
    python run_tracking.py plans/motion.json --show --hardware    # the same plan on the real robots
    python plot_results.py --compare                              # simulation against reality

The robots first drive to their start points by themselves and wait there. The
plan clock then starts for all of them together. Logs are runs/*-sim.csv and runs/*-real.csv.
"""

import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import threading
import time
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import omnibot_lab
from arena import load_calibration
from omnibot_lab import Omnibot, control_loop
from tracking import Settings, control, estimate
from trajectory import check_plan, load_plan, slow_down
from workspace import DRIVE, outside

PERIOD = 0.1
STATUS = Path(__file__).with_name("runs") / "status.json"  # read by show_arena.py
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
        self.sim_start = {port: path.sample(0)[0] for port, path in plan.items()}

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


def run(plan, settings, simulate=True, noise=0.0, offset=0.0, speed=1.0, delay=0, rng=random, watch=None):
    """Return (log rows, reason the run ended). Any problem stops all robots.

    plan is {port: Trajectory}.
    Simulated faults: noise and offset are position errors in metres, speed is
    the share of the command that is really driven, delay is the age of the
    reported position in control cycles. watch(phase, t, targets, positions) is
    called every cycle, for the live view.
    """
    guide = TimedPlan(plan)
    ports, rows = guide.ports, []
    heading, position, last_pose, allowed_outside = {}, {}, {}, {}
    velocity = dict.fromkeys(ports, (0.0, 0.0))
    frozen, lost = dict.fromkeys(ports, 0.0), dict.fromkeys(ports, 0.0)
    offsets, history, first = {}, {port: [] for port in ports}, {port: [] for port in ports}
    for port in ports:
        angle = rng.uniform(0, math.tau)
        offsets[port] = (offset * math.cos(angle), offset * math.sin(angle))

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(len(ports)))
        robots = {}
        # Stop all robots at once: one that does not answer must not delay stopping the others.
        stack.callback(lambda: together(pool, [(robot.__exit__, None, None, None) for robot in robots.values()]))
        for port in ports:
            robots[port] = Omnibot(port, simulate=simulate).__enter__()
        if simulate:  # the lab simulator would start some robots outside this arena
            for port, robot in robots.items():
                robot._pose = (*guide.sim_start[port], 0.0)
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
                history[port].append((x, y))
                x, y = history[port][-1 - min(delay, len(history[port]) - 1)]
                measured = (x + offsets[port][0] + rng.gauss(0, noise),
                            y + offsets[port][1] + rng.gauss(0, noise))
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
            factor, moves = speed / settings.velocity_gain, []
            for port, (vx, vy) in commands.items():
                turn = math.remainder(heading[port] - poses[port][2], math.tau)
                moves.append((robots[port].set_velocity, factor * vx, factor * vy, settings.k_yaw * turn))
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
    gaps = [math.dist((a.x, a.y), (b.x, b.y)) for c in cycles for a in c for b in c if a.port < b.port]
    print(f"closest two robots came (centre to centre): {min(gaps):.2f} m" if gaps
          else "only one robot")
    print(f"loop time: mean {1000 * sum(c[0].dt for c in cycles) / len(cycles):.0f} ms, "
          f"max {1000 * max(c[0].dt for c in cycles):.0f} ms (target {1000 * PERIOD:.0f})")


def write_status(phase, t, targets, positions):
    """For show_arena.py. A problem here must never disturb the control loop."""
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
        raise ValueError("no arena calibration. Run set_depot.py first")
    (_, _), (length, _), (_, _), (_, width) = calibration.outline
    if abs(length - DRIVE[0]) > 0.3 or abs(width - DRIVE[1]) > 0.3:
        raise ValueError(f"the calibrated area is {length:.2f} x {width:.2f} m, but workspace.py "
                         f"expects {DRIVE[0]} x {DRIVE[1]} m")


def main():
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", help="plan file, see plan_motion.py")
    parser.add_argument("--hardware", action="store_true", help="drive the real robots")
    parser.add_argument("--port", type=int, help="use this robot for a one-robot plan")
    parser.add_argument("--show", action="store_true", help="open the live arena window")
    parser.add_argument("--kp", type=float, default=defaults.kp)
    parser.add_argument("--smoothing", type=float, default=defaults.smoothing)
    parser.add_argument("--velocity-gain", type=float, default=defaults.velocity_gain,
                        help="actual / commanded speed (default 1)")
    parser.add_argument("--plan-speed", type=float, default=0.10,
                        help="slow down a timed plan that is faster than this [m/s] (default 0.10)")
    parser.add_argument("--fast", type=float, default=3.0, metavar="N",
                        help="simulation plays N times faster (default 3); real robots ignore this")
    parser.add_argument("--plot", action="store_true", help="show the tracking result afterwards")
    args = parser.parse_args()
    if not 0 < args.plan_speed <= 0.15:
        parser.error("--plan-speed must be above 0 and at most 0.15")
    if not 1 <= args.fast <= 5:
        parser.error("--fast must be between 1 and 5")
    if args.hardware:
        args.fast = 1.0
    if args.velocity_gain <= 0 or args.kp < 0 or not 0 < args.smoothing <= 1:
        parser.error("need --velocity-gain > 0, --kp >= 0 and 0 < --smoothing <= 1")
    settings = Settings(kp=args.kp, smoothing=args.smoothing, velocity_gain=args.velocity_gain)
    try:
        plan, factor = slow_down(load_plan(args.plan, args.port), args.plan_speed)
        if factor > 1:
            print(f"plan slowed down to {args.plan_speed:g} m/s: all times x {factor:.2f}")
        for warning in check_plan(plan, settings.min_distance):
            print("warning:", warning)
        if args.hardware:
            check_calibration()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.plan}: {error}\n")
    if args.hardware:
        input(f"Robots {sorted(plan)} will drive to their start points and then "
              "follow the plan. Clear the floor, press Enter. ")
    if args.show:
        command = [sys.executable, str(Path(__file__).with_name("show_arena.py")), args.plan,
                   "--since", str(time.time()), "--fast", str(args.fast),
                   "--plan-speed", str(args.plan_speed)]
        command += ["--port", str(args.port)] if args.port else []
        command += ["--hardware"] if args.hardware else []
        subprocess.Popen(command)  # a separate process, so drawing never delays control

    if not args.hardware:
        speed_up(args.fast)
    rows, reason = run(plan, settings, not args.hardware,
                       watch=write_status if args.show else None)
    print(reason)
    if rows:
        summarize(rows)
        path = Path("runs") / time.strftime(f"%Y%m%d-%H%M%S-{'real' if args.hardware else 'sim'}.csv")
        path.parent.mkdir(exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows([Row._fields, *rows])
        shutil.copyfile(args.plan, path.with_suffix(".json"))  # the plan, for the plots
        print("log:", path)
        if args.plot:
            subprocess.Popen([sys.executable, str(Path(__file__).with_name("plot_results.py")), str(path)])


if __name__ == "__main__":
    main()
