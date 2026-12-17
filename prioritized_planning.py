from path_planning import (
    Grid,
    ReservationTable,
    space_time_astar,
    path_to_trajectory,
)


# ==================================================
# 1. Plan one robot through multiple destinations
# ==================================================

def plan_route(grid, start, goals, reservations):

    full_path = [(*start, 0)]

    current_position = start
    current_time = 0

    # A robot without assigned customers stays at its start
    if not goals:
        if reservations.can_hold(full_path[0]):
            return full_path
        return None

    for index, goal in enumerate(goals):

        # Only the final destination requires permanent
        # stationary occupancy.
        is_final_goal = index == len(goals) - 1

        segment = space_time_astar(
            grid=grid,
            start=current_position,
            goal=goal,
            start_time=current_time,
            reservations=reservations,
            hold_goal=is_final_goal,
        )

        if segment is None:
            return None

        # Skip the first state because it is already
        # the last state in full_path.
        full_path.extend(segment[1:])

        # Continue from the destination and arrival time.
        current_position = goal
        current_time = segment[-1][2]

    return full_path


# ==================================================
# 2. Prioritized multi-robot planning
# ==================================================

def prioritized_planning(
    grid,
    starts,
    routes,
    priority_order,
):

    if (
        len(priority_order) != len(starts)
        or set(priority_order) != set(starts)
        or set(routes) != set(starts)
    ):
        raise ValueError("Inconsistent robot IDs")

    for start in starts.values():
        if not grid.is_valid_position(*start):
            raise ValueError(f"Invalid start: {start}")

    planned_paths = {}

    for index, robot_id in enumerate(priority_order):

        print(f"Planning Robot {robot_id}...")

        reservations = ReservationTable(grid)

        # Reserve trajectories of higher-priority robots.
        for path in planned_paths.values():
            reservations.reserve(path)

        # Treat lower-priority robots as stationary
        # obstacles until their trajectories are planned.
        for other_id in priority_order[index + 1:]:

            stationary_path = [
                (*starts[other_id], 0)
            ]

            reservations.reserve(stationary_path)

        # Plan the current robot's entire route.
        path = plan_route(
            grid=grid,
            start=starts[robot_id],
            goals=routes[robot_id],
            reservations=reservations,
        )

        if path is None:
            raise RuntimeError(
                f"No feasible route for Robot {robot_id}"
            )

        planned_paths[robot_id] = path

    return planned_paths


# ==================================================
# 3. Validate all planned trajectories
# ==================================================

def validate_paths(grid, paths):

    for robot_id, path in paths.items():

        reservations = ReservationTable(grid)

        # Reserve every other robot's trajectory.
        for other_id, other_path in paths.items():

            if other_id != robot_id:
                reservations.reserve(other_path)

        # Check initial position.
        if not reservations.is_move_safe(
            path[0], path[0]
        ):
            return False

        # Check every movement.
        for current, next_state in zip(
            path, path[1:]
        ):

            if not reservations.is_move_safe(
                current, next_state
            ):
                return False

        # Check stationary occupancy at final destination.
        if not reservations.can_hold(path[-1]):
            return False

    return True


# ==================================================
# 4. Test
# ==================================================

if __name__ == "__main__":

    grid = Grid(
        width=3.0,
        height=2.0,
        resolution=0.1,
        robot_radius=0.13,
    )

    starts = {
        "A": (4, 8),
        "B": (9, 3),
        "C": (18, 13),
    }

    # Ordered destinations for each robot.
    # These will later come from OR-Tools.
    routes = {
        "A": [(10, 8), (14, 8)],
        "B": [(9, 9), (9, 13)],
        "C": [(12, 13), (4, 13)],
    }

    priority_order = ["A", "B", "C"]

    paths = prioritized_planning(
        grid,
        starts,
        routes,
        priority_order,
    )

    assert validate_paths(grid, paths), "Collision detected"

    print("\nAll trajectories are collision-free.")

    # Convert discrete paths to physical coordinates.
    trajectories = {
        robot_id: path_to_trajectory(grid, path)
        for robot_id, path in paths.items()
    }

    for robot_id, trajectory in trajectories.items():

        print(f"\nRobot {robot_id}")
        print(f"Number of movements: {len(trajectory) - 1}")
        print(f"Arrival time: {trajectory[-1][2]:.2f} s")

        for x, y, t in trajectory:
            print(f"  x={x:.2f}, y={y:.2f}, t={t:.2f}")