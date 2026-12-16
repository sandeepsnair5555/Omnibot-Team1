"""Euclidean distance matrix for positions on a discrete 0.1 m grid."""

import math

# Grid size in metres, including the boundary points.
width = 3.0
height = 2.0
delta = 0.1

# Enter positions directly in metres, in multiples of delta.
# The first position is the depot; the rest are customers.
positions = [
    (0.0, 0.0),
    (0.5, 0.3),
    (1.2, 1.0),
    (2.5, 1.7),
    (3.0, 2.0),
]

for x, y in positions:
    if not (0 <= x <= width and 0 <= y <= height):
        raise ValueError(f"Position {(x, y)} is outside the grid.")
    if any(not math.isclose(value / delta, round(value / delta),
                            rel_tol=0, abs_tol=1e-8) for value in (x, y)):
        raise ValueError(f"Position {(x, y)} must use {delta} m intervals.")

# distance[i][j] = sqrt((xi - xj)**2 + (yi - yj)**2), in metres.
distance_matrix = [
    [math.hypot(x1 - x2, y1 - y2) for x2, y2 in positions]
    for x1, y1 in positions
]

if __name__ == "__main__":
    print("Positions (metres):", positions)
    print("Euclidean distance matrix (metres):")
    for row in distance_matrix:
        print([round(distance, 4) for distance in row])
