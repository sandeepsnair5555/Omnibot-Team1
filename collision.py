import numpy as np


ROBOT_RADIUS = 0.13
SAFETY_MARGIN = 0.02

MIN_SEPARATION = 2 * ROBOT_RADIUS + SAFETY_MARGIN


def minimum_distance(a_start, a_end, b_start, b_end):
    """
    Calculate the minimum distance between two robots
    moving linearly over the same time interval.

    All positions are physical coordinates in metres.
    """

    a_start = np.asarray(a_start, dtype=float)
    a_end = np.asarray(a_end, dtype=float)

    b_start = np.asarray(b_start, dtype=float)
    b_end = np.asarray(b_end, dtype=float)

    # Initial relative position
    r = a_start - b_start

    # Relative displacement over one planning step
    v = (a_end - a_start) - (b_end - b_start)

    # Squared magnitude of relative displacement
    v_squared = np.dot(v, v)

    # If relative position remains constant
    if v_squared < 1e-12:
        return np.linalg.norm(r)

    # Time fraction at which robots are closest
    alpha = -np.dot(r, v) / v_squared

    # Restrict to the current time interval
    alpha = np.clip(alpha, 0.0, 1.0)

    # Relative position at closest approach
    closest = r + alpha * v

    return np.linalg.norm(closest)


def has_collision(
    a_start,
    a_end,
    b_start,
    b_end,
    min_separation=MIN_SEPARATION,
):
    """Check for collision during simultaneous movement."""

    distance = minimum_distance(
        a_start,
        a_end,
        b_start,
        b_end,
    )

    return distance < min_separation


# ==================================================
# Tests
# ==================================================

if __name__ == "__main__":

    scenarios = [
        (
            "Safe parallel movement",
            (0.5, 0.5), (0.6, 0.5),
            (0.5, 0.9), (0.6, 0.9),
            False,
        ),
        (
            "Parallel movement too close",
            (0.5, 0.5), (0.6, 0.5),
            (0.5, 0.7), (0.6, 0.7),
            True,
        ),
        (
            "Exchanging positions",
            (0.5, 0.5), (0.6, 0.5),
            (0.6, 0.5), (0.5, 0.5),
            True,
        ),
        (
            "Approaching stationary robot",
            (0.5, 0.5), (0.6, 0.5),
            (0.8, 0.5), (0.8, 0.5),
            True,
        ),
        (
            "Safe endpoints but unsafe during movement",
            (0.5, 0.5), (0.5, 0.6),
            (0.8, 0.6), (0.7, 0.8),
            True,
        ),
    ]

    for name, a0, a1, b0, b1, expected in scenarios:

        distance = minimum_distance(a0, a1, b0, b1)
        collision = has_collision(a0, a1, b0, b1)

        print(name)
        print(f"  Minimum distance: {distance:.4f} m")
        print(f"  Collision: {collision}")

        assert collision == expected, name

    print("\nAll collision tests passed.")