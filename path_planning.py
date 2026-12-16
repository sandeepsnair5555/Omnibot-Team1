import math
import heapq

from collision import has_collision, SAFETY_MARGIN


TIME_STEP = 1.5
MAX_SPEED = 0.15

MOVES = [
    (1, 0), (-1, 0),
    (0, 1), (0, -1),
    (1, 1), (1, -1),
    (-1, 1), (-1, -1),
    (0, 0),
]


# ==================================================
# 1. Grid representation
# ==================================================

class Grid:

    def __init__(
        self,
        width=3.0,
        height=2.0,
        resolution=0.1,
        robot_radius=0.13,
    ):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.robot_radius = robot_radius

        self.nx = math.floor(width / resolution + 1e-9)
        self.ny = math.floor(height / resolution + 1e-9)

    def grid_to_world(self, i, j):
        x = (i + 0.5) * self.resolution
        y = (j + 0.5) * self.resolution
        return x, y

    def world_to_grid(self, x, y):
        i = math.floor(x / self.resolution)
        j = math.floor(y / self.resolution)
        return i, j

    def is_valid_position(self, i, j):

        if not (0 <= i < self.nx and
                0 <= j < self.ny):
            return False

        x, y = self.grid_to_world(i, j)

        return (
            self.robot_radius <= x
            <= self.width - self.robot_radius
            and
            self.robot_radius <= y
            <= self.height - self.robot_radius
        )


# ==================================================
# 2. Reservation table (NEW)
# ==================================================

class ReservationTable:

    def __init__(self, grid, safety_margin=SAFETY_MARGIN):

        self.grid = grid

        self.min_separation = (
            2 * grid.robot_radius + safety_margin
        )

        self.paths = []
        self.last_time = 0

    def reserve(self, path):
        """Store a previously planned robot's path."""

        if not path or any(
            b[2] != a[2] + 1
            for a, b in zip(path, path[1:])
        ):
            raise ValueError(
                "Expected consecutive space-time states"
            )

        self.paths.append(tuple(path))

        self.last_time = max(
            self.last_time,
            path[-1][2],
        )

    def position_at(self, path, t):
        """Get a reserved robot's physical position at time t."""

        start_time = path[0][2]

        index = t - start_time

        # Before departure: robot remains at its start.
        # After arrival: robot remains at its destination.
        index = max(0, min(index, len(path) - 1))

        i, j, _ = path[index]

        return self.grid.grid_to_world(i, j)

    def is_move_safe(self, current, next_state):
        """Check candidate movement against reserved robots."""

        i, j, t = current
        ni, nj, nt = next_state

        # Candidate robot's physical positions
        a_start = self.grid.grid_to_world(i, j)
        a_end = self.grid.grid_to_world(ni, nj)

        # Check every previously planned robot
        for path in self.paths:

            b_start = self.position_at(path, t)
            b_end = self.position_at(path, nt)

            if has_collision(
                a_start,
                a_end,
                b_start,
                b_end,
                min_separation=self.min_separation,
            ):
                return False

        return True

    def can_hold(self, state):
        """Check whether a robot can remain at this position."""

        i, j, t = state

        if not self.is_move_safe(state, state):
            return False

        for future_t in range(t, self.last_time):

            current = (i, j, future_t)
            next_state = (i, j, future_t + 1)

            if not self.is_move_safe(current, next_state):
                return False

        return True


# ==================================================
# 3. A* heuristic
# ==================================================

def heuristic(i, j, goal):

    goal_i, goal_j = goal

    return max(
        abs(i - goal_i),
        abs(j - goal_j),
    )


# ==================================================
# 4. Path reconstruction
# ==================================================

def reconstruct_path(parent, state):

    path = []

    while state is not None:
        path.append(state)
        state = parent[state]

    path.reverse()

    return path


# ==================================================
# 5. Space-time A* (UPDATED)
# ==================================================

def space_time_astar(
    grid,
    start,
    goal,
    start_time=0,
    max_steps=100,
    reservations=None,
    hold_goal=True,
):

    if not grid.is_valid_position(*start):
        raise ValueError("Invalid starting position")

    if not grid.is_valid_position(*goal):
        raise ValueError("Invalid goal position")

    start_state = (*start, start_time)

    # Check starting position against other robots
    if reservations is not None:
        if not reservations.is_move_safe(
            start_state, start_state
        ):
            return None

    open_set = []

    h = heuristic(*start, goal)

    heapq.heappush(
        open_set,
        (h, h, start_state),
    )

    parent = {start_state: None}

    while open_set:

        _, _, current = heapq.heappop(open_set)

        i, j, t = current

        # NEW: Check whether we can safely stay at the goal
        if (i, j) == goal:

            if (
                reservations is None
                or not hold_goal
                or reservations.can_hold(current)
            ):
                return reconstruct_path(parent, current)

        if t - start_time >= max_steps:
            continue

        for di, dj in MOVES:

            ni = i + di
            nj = j + dj
            nt = t + 1

            if not grid.is_valid_position(ni, nj):
                continue

            next_state = (ni, nj, nt)

            if next_state in parent:
                continue

            # NEW: Check collisions during movement
            if reservations is not None:

                if not reservations.is_move_safe(
                    current, next_state
                ):
                    continue

            g = nt - start_time
            h = heuristic(ni, nj, goal)
            f = g + h

            parent[next_state] = current

            heapq.heappush(
                open_set,
                (f, h, next_state),
            )

    return None


# ==================================================
# 6. Convert to physical trajectories
# ==================================================

def path_to_trajectory(grid, path):

    trajectory = []

    for i, j, t in path:

        x, y = grid.grid_to_world(i, j)

        physical_time = t * TIME_STEP

        trajectory.append((x, y, physical_time))

    return trajectory


# ==================================================
# 7. Test with two robots
# ==================================================

if __name__ == "__main__":

    grid = Grid(width=3.0, height=2.0)

    reservations = ReservationTable(grid)

    # Manually define Robot A's straight-line path
    path_a = [
        (4 + t, 8, t)
        for t in range(11)
    ]

    # Reserve Robot A's trajectory
    reservations.reserve(path_a)

    # Verify that a conflicting movement is rejected
    assert not reservations.is_move_safe(
        (9, 7, 4),
        (9, 8, 5),
    )

    # Plan Robot B while avoiding Robot A
    path_b = space_time_astar(
        grid,
        start=(9, 3),
        goal=(9, 13),
        reservations=reservations,
    )

    if path_b is None:
        raise RuntimeError("No path found for Robot B")

    # Verify every movement in Robot B's path
    for current, next_state in zip(
        path_b, path_b[1:]
    ):
        assert reservations.is_move_safe(
            current, next_state
        )

    assert reservations.can_hold(path_b[-1])

    print("Robot A path:")
    for state in path_a:
        print(state)

    print("\nRobot B path:")
    for state in path_b:
        print(state)

    print("\nRobot B arrival time:",
          path_b[-1][2] * TIME_STEP, "seconds")

    print("\nAll reservation tests passed.")