"""Mark the workspace corners by placing a stationary Omnibot on each one."""

import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

from arena import CALIBRATION_PATH, CORNER_NAMES, ArenaCalibration
from omnibot_lab import Omnibot

CORNER_PROMPTS = (
    "the origin (0, 0)",
    "the adjacent corner along positive x",
    "the diagonally opposite corner",
    "the adjacent corner along positive y",
)


def collect_corners(robot, count, interval):
    samples = {}
    corners = {}
    for name, prompt in zip(CORNER_NAMES, CORNER_PROMPTS):
        input(f"Place the robot centre at {prompt}, then press Enter. ")
        print(f"Keep the robot still while collecting {count} samples.", flush=True)
        readings = []
        time.sleep(interval)
        for index in range(count):
            if index:
                time.sleep(interval)
            readings.append(robot.tracker_pose()[:2])
        x, y = map(statistics.fmean, zip(*readings))
        spread = max(math.hypot(sx - x, sy - y) for sx, sy in readings)
        print(f"Tracker mean ({x:.3f}, {y:.3f}) m, max deviation {spread:.3f} m")
        samples[name] = readings
        corners[name] = (x, y)
    return corners, samples


def save_calibration(corners, samples, path):
    calibration = ArenaCalibration(corners)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        pending.write_text(json.dumps({"corners": corners, "samples": samples}, indent=2) + "\n",
                           encoding="utf-8")
        pending.replace(path)
    return calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True, help="assigned robot port, e.g. 9004")
    parser.add_argument("--samples", type=int, default=20, help="samples per corner (default 20)")
    parser.add_argument("--interval", type=float, default=0.15,
                        help="seconds between samples (default 0.15)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.samples < 2:
        parser.error("--samples must be at least 2")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive and finite")

    print("Close student.py before calibrating. Move the robot by hand between corners.")
    print("Visit the corners counterclockwise, with positive y to the left of positive x.")
    try:
        with Omnibot(args.port, simulate=False, use_calibration=False) as robot:
            corners, samples = collect_corners(robot, args.samples, args.interval)
        calibration = save_calibration(corners, samples, CALIBRATION_PATH)
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "\nCalibration cancelled. The previous file is still in place if one exists.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Calibration failed: {error}\n")

    print(f"Saved {CALIBRATION_PATH}")
    for name, (x, y) in zip(CORNER_NAMES, calibration.outline):
        print(f"  {name:>8} in arena coordinates ({x:.3f}, {y:.3f}) m")
    print("Restart student.py and plot_live.py to use these coordinates.")


if __name__ == "__main__":
    main()
