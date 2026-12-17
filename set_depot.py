"""Choose where (0, 0) is by placing one robot by hand twice. Nothing drives.

    python set_depot.py --port 9003

1. Put the robot where the depot should be.
2. Carry it 1 to 2 m along the long side of the arena, to show the x direction.

The arena then reaches 2.4 m ahead (x) and 1.4 m to the left (y) of the depot.
This replaces calibrate_arena.py and writes the same file.
"""

import argparse
import math
import time
from statistics import median

from arena import CALIBRATION_PATH
from calibrate_arena import save_calibration
from omnibot_lab import Omnibot
from workspace import DRIVE, POSITION_ERROR

MIN_DISTANCE = 0.8  # m; a short baseline makes the x direction inaccurate


def corners_from(depot, ahead):
    """Tracker coordinates of the drive-area corners."""
    distance = math.dist(depot, ahead)
    if distance < MIN_DISTANCE:
        raise ValueError(f"the two positions are only {distance:.2f} m apart, need {MIN_DISTANCE} m")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    try:
        with Omnibot(args.port, simulate=False, use_calibration=False) as robot:
            depot, first = measure(robot, "1/2: Put the robot where you want the depot (0, 0).")
            ahead, second = measure(robot, "2/2: Carry it 1 to 2 m straight along the long side.")
        save_calibration(corners_from(depot, ahead), {"depot": first, "ahead": second}, CALIBRATION_PATH)
    except (KeyboardInterrupt, EOFError):
        parser.exit(1, "\nCancelled, nothing saved.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Failed, nothing saved: {error}\n")
    print(f"Saved. The second position is {math.dist(depot, ahead):.2f} m from the depot; "
          "check that with a tape measure if you can.")


if __name__ == "__main__":
    main()
