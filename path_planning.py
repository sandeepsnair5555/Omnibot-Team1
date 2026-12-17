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
# 2. Reservation table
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

        start_time = path[0][2]
        index = t - start_time

        index = max(
            0, min(index, len(path) - 1)
        )

        i, j, _ = path[index]

        return self.grid.grid_to_world(i, j)

    def is_move_safe(self, current, next_state):

        i, j, t = current
        ni, nj, nt = next_state

        a_start = self.grid.grid_to_world(i, j)
        a_end = self.grid.grid_to_world(ni, nj)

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

        i, j, t = state

        if not self.is_move_safe(state, state):
            return False

        for future_t in range(t, self.last_time):

            current = (i, j, future_t)
            next_state = (i, j, future_t + 1)

            if not self.is_move_safe(
                current, next_state
            ):
                return False

        return True


# ==================================================
# 3. Movement cost (NEW)
# ==================================================

def movement_cost(di, dj):

    # Waiting costs one unit.
    if di == 0 and dj == 0:
        return 1.0

    # Orthogonal: 1
    # Diagonal: sqrt(2)
    return math.hypot(di, dj)


# ==================================================
# 4. Octile heuristic (NEW)
# ==================================================

def heuristic(i, j, goal):

    goal_i, goal_j = goal

    dx = abs(i - goal_i)
    dy = abs(j - goal_j)

    return (
        max(dx, dy)
        + (math.sqrt(2) - 1) * min(dx, dy)
    )


# ==================================================
# 5. Path reconstruction
# ==================================================

def reconstruct_path(parent, state):

    path = []

    while state is not None:

        path.append(state)
        state = parent[state]

    path.reverse()

    return path


# ==================================================
# 6. Space-time A* (UPDATED)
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

    if reservations is not None:

        if not reservations.is_move_safe(
            start_state, start_state
        ):
            return None

    open_set = []

    h = heuristic(*start, goal)

    # NEW: Queue stores (f, h, g, state)
    heapq.heappush(
        open_set,
        (h, h, 0.0, start_state),
    )

    parent = {start_state: None}

    # NEW: Store best accumulated cost for each state
    g_cost = {start_state: 0.0}

    while open_set:

        _, _, g, current = heapq.heappop(open_set)

        # NEW: Ignore outdated queue entries
        if g > g_cost[current] + 1e-9:
            continue

        i, j, t = current

        # Goal reached
        if (i, j) == goal:

            if (
                reservations is None
                or not hold_goal
                or reservations.can_hold(current)
            ):
                return reconstruct_path(parent, current)

        # Limit the temporal search horizon
        if t - start_time >= max_steps:
            continue

        for di, dj in MOVES:

            ni = i + di
            nj = j + dj

            # Physical time still advances by ONE step.
            nt = t + 1

            if not grid.is_valid_position(ni, nj):
                continue

            next_state = (ni, nj, nt)

            # Continuous collision checking
            if reservations is not None:

                if not reservations.is_move_safe(
                    current, next_state
                ):
                    continue

            # NEW: Accumulate movement-dependent cost
            new_g = g + movement_cost(di, dj)

            # NEW: Only reject if we already have
            # an equally good or cheaper path.
            if new_g >= g_cost.get(
                next_state, math.inf
            ) - 1e-9:
                continue

            h = heuristic(ni, nj, goal)
            f = new_g + h

            # Update best known path
            g_cost[next_state] = new_g
            parent[next_state] = current

            heapq.heappush(
                open_set,
                (f, h, new_g, next_state),
            )

    return None


# ==================================================
# 7. Convert to physical trajectories
# ==================================================

def path_to_trajectory(grid, path):

    trajectory = []

    for i, j, t in path:

        x, y = grid.grid_to_world(i, j)

        physical_time = t * TIME_STEP

        trajectory.append((x, y, physical_time))

    return trajectory


# ==================================================
# 8. Calculate physical path length (NEW)
# ==================================================

def path_length(grid, path):

    distance = 0.0

    for a, b in zip(path, path[1:]):

        di = b[0] - a[0]
        dj = b[1] - a[1]

        distance += (
            math.hypot(di, dj) * grid.resolution
        )

    return distance


# ==================================================
# 9. Tests
# ==================================================

if __name__ == "__main__":

    grid = Grid(width=3.0, height=2.0)

    # Test 1: Horizontal movement
    path = space_time_astar(
        grid,
        start=(2, 8),
        goal=(12, 8),
    )

    print("Straight-line test:")

    for state in path:
        print(state)

    distance = path_length(grid, path)

    print(f"Distance: {distance:.3f} m")
    print(f"Arrival time: {path[-1][2] * TIME_STEP:.2f} s")

    assert math.isclose(distance, 1.0)
    assert all(j == 8 for i, j, t in path)

    # Test 2: Green robot's first journey
    path = space_time_astar(
        grid,
        start=(2, 14),
        goal=(9, 16),
    )

    print("\nDiagonal movement test:")

    for state in path:
        print(state)

    distance = path_length(grid, path)

    print(f"Distance: {distance:.3f} m")

    expected = 0.1 * (5 + 2 * math.sqrt(2))

    assert math.isclose(distance, expected)

    # Test 3: Collision avoidance
    reservations = ReservationTable(grid)

    path_a = [
        (4 + t, 8, t)
        for t in range(11)
    ]

    reservations.reserve(path_a)

    path_b = space_time_astar(
        grid,
        start=(9, 3),
        goal=(9, 13),
        reservations=reservations,
    )

    assert path_b is not None

    for current, next_state in zip(
        path_b, path_b[1:]
    ):
        assert reservations.is_move_safe(
            current, next_state
        )

    assert reservations.can_hold(path_b[-1])

    print("\nAll planning tests passed.")