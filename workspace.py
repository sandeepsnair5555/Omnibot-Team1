"""The 3 x 2 m arena. Coordinates are robot centres, with the depot at (0, 0).

The depot is MARGIN inside the floor corner, so a robot standing on it is
fully on the floor even when the position is wrong by 15 cm:

    floor       x from -0.3 to 2.7,  y from -0.3 to 1.7   (3 x 2 m)
    drive area  x from  0.0 to 2.4,  y from  0.0 to 1.4   (allowed centres)
"""

import math

FLOOR = (3.0, 2.0)     # m
ROBOT_RADIUS = 0.15    # m, ASSUMED (wheels are 0.13 m from the centre): measure it
POSITION_ERROR = 0.15  # m, worst expected
MARGIN = ROBOT_RADIUS + POSITION_ERROR
DRIVE = (round(FLOOR[0] - 2 * MARGIN, 3), round(FLOOR[1] - 2 * MARGIN, 3))
GRID = 0.1             # m, as in Problem1.py and path_planning.py
STARTS = [(0.0, 0.0), (0.0, 0.6), (0.0, 1.2)]  # every robot has its own depot


def grid_points():
    return [(round(i * GRID, 3), round(j * GRID, 3))
            for i in range(round(DRIVE[0] / GRID) + 1) for j in range(round(DRIVE[1] / GRID) + 1)]


# The possible customers: all grid points that leave room around the depots.
CUSTOMERS = [c for c in grid_points() if min(math.dist(c, start) for start in STARTS) >= 0.6 - 1e-6]


def outside(position):
    """How far [m] a position is beyond the drive area (0 = inside)."""
    return max(0.0, *(max(-p, p - size) for p, size in zip(position, DRIVE)))


def keep_inside(position, velocity):
    """Drop the velocity component that leads out of the drive area."""
    return tuple(0.0 if (p <= 0 and v < 0) or (p >= size and v > 0) else v
                 for p, v, size in zip(position, velocity, DRIVE))
