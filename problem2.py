"""
Alternative VRP problem for testing prioritized planning.

Based on problem1.py, with:
- Individual robot starting and ending positions.
- Customers located at valid grid centres.
- Integration with space-time A* and prioritized planning.
"""

import numpy as np

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

from path_planning import Grid, path_to_trajectory
from prioritized_planning import (
    prioritized_planning,
    validate_paths,
)


# ==================================================
# 1. World definition
# ==================================================

grid = Grid(
    width=3.0,
    height=2.0,
    resolution=0.1,
    robot_radius=0.13,
)

n_customers = 6
n_robots = 3

# Individual robot starting positions (grid indices)
start_cells = [
    (2, 6),
    (2, 10),
    (2, 14),
]

# Convert robot starting positions into metres
start_positions = np.array([
    grid.grid_to_world(*cell)
    for cell in start_cells
])
"""
# Generate valid customer cells.
# Keep customers away from the depot area.
valid_cells = [
    (i, j)
    for i in range(8, grid.nx)
    for j in range(grid.ny)
    if grid.is_valid_position(i, j)
]

# Fixed seed for reproducible experiments
rng = np.random.default_rng(42)

customer_indices = rng.choice(
    len(valid_cells),
    size=n_customers,
    replace=False,
)

customer_cells = [
    valid_cells[k]
    for k in customer_indices
]
"""

# Deliberately clustered customers for collision testing
customer_cells = [
    (17, 8),
    (18, 8),
    (17, 10),
    (18, 10),
    (17, 12),
    (18, 12),
]

customer_positions = np.array([
    grid.grid_to_world(*cell)
    for cell in customer_cells
])

# Nodes 0-3: individual robot depots
# Nodes 4-7: customers
global_positions = np.vstack((
    start_positions,
    customer_positions,
))

n_nodes = len(global_positions)


# ==================================================
# 2. Distance matrix
# ==================================================

distance_matrix = np.zeros(
    (n_nodes, n_nodes),
    dtype=int,
)

for i in range(n_nodes):
    for j in range(n_nodes):

        distance_matrix[i, j] = round(
            np.linalg.norm(
                global_positions[i]
                - global_positions[j]
            ) * 100
        )


# ==================================================
# 3. VRP data model
# ==================================================

def create_data_model():

    data = {}

    data["distance_matrix"] = distance_matrix.tolist()
    data["positions"] = global_positions.tolist()

    data["num_vehicles"] = n_robots

    # Individual start and end nodes
    data["starts"] = list(range(n_robots))
    data["ends"] = list(range(n_robots))

    # Zero demand at depot nodes
    #data["demands"] = [0] * n_robots + [2, 1, 1, 1]
    data["demands"] = [0] * n_robots + [1] * n_customers
    
    data["vehicle_capacities"] = [2] * n_robots

    return data


# ==================================================
# 4. Extract VRP solution
# ==================================================

def print_solution(data, manager, routing, solution):

    print(f"\nObjective: {solution.ObjectiveValue()}")

    robot_positions = {}

    max_route_distance = 0

    for vehicle_id in range(data["num_vehicles"]):

        index = routing.Start(vehicle_id)

        route_nodes = []
        route_distance = 0

        while not routing.IsEnd(index):

            route_nodes.append(
                manager.IndexToNode(index)
            )

            previous_index = index

            index = solution.Value(
                routing.NextVar(index)
            )

            route_distance += routing.GetArcCostForVehicle(
                previous_index,
                index,
                vehicle_id,
            )

        route_nodes.append(
            manager.IndexToNode(index)
        )

        robot_positions[vehicle_id] = np.array([
            data["positions"][node]
            for node in route_nodes
        ])

        print(f"\nRobot {vehicle_id}:")
        print("Route nodes:", route_nodes)
        print("Ordered physical positions:")
        print(robot_positions[vehicle_id])

        print(
            f"Route distance: "
            f"{route_distance / 100:.2f} m"
        )

        max_route_distance = max(
            route_distance,
            max_route_distance,
        )

    print(
        f"\nMaximum route distance: "
        f"{max_route_distance / 100:.2f} m"
    )

    return robot_positions


# ==================================================
# 5. Solve the VRP
# ==================================================

def main():

    data = create_data_model()

    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]),
        data["num_vehicles"],
        data["starts"],
        data["ends"],
    )

    routing = pywrapcp.RoutingModel(manager)

    # Customer demand
    def demand_callback(from_index):

        from_node = manager.IndexToNode(from_index)

        return data["demands"][from_node]

    demand_callback_index = (
        routing.RegisterUnaryTransitCallback(
            demand_callback
        )
    )

    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        data["vehicle_capacities"],
        True,
        "Capacity",
    )

    # Distance between nodes
    def distance_callback(from_index, to_index):

        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)

        return data["distance_matrix"][from_node][to_node]

    transit_callback_index = (
        routing.RegisterTransitCallback(
            distance_callback
        )
    )

    routing.SetArcCostEvaluatorOfAllVehicles(
        transit_callback_index
    )

    routing.AddDimension(
        transit_callback_index,
        0,
        3000,
        True,
        "Distance",
    )

    distance_dimension = (
        routing.GetDimensionOrDie("Distance")
    )

    distance_dimension.SetGlobalSpanCostCoefficient(100)

    # Same search strategy as problem1.py
    search_parameters = (
        pywrapcp.DefaultRoutingSearchParameters()
    )

    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy
        .PATH_CHEAPEST_ARC
    )

    solution = routing.SolveWithParameters(
        search_parameters
    )

    if solution is None:
        raise RuntimeError("No VRP solution found")

    return print_solution(
        data,
        manager,
        routing,
        solution,
    )


# ==================================================
# 6. Connect VRP solution to prioritized planning
# ==================================================

def run_path_planning(robot_positions):

    starts = {}
    routes = {}

    for robot_id, positions in robot_positions.items():

        # Convert the first physical position to grid indices
        starts[robot_id] = grid.world_to_grid(
            *positions[0]
        )

        # Convert all remaining destinations to grid indices.
        # This includes the return to the robot's depot.
        routes[robot_id] = [
            grid.world_to_grid(*position)
            for position in positions[1:]
        ]

    priority_order = list(starts.keys())

    print("\n" + "=" * 50)
    print("PRIORITIZED PATH PLANNING")
    print("=" * 50)

    print("\nStarting cells:", starts)
    print("Assigned routes:", routes)

    paths = prioritized_planning(
        grid=grid,
        starts=starts,
        routes=routes,
        priority_order=priority_order,
    )

    assert validate_paths(grid, paths), (
        "Collision detected"
    )

    print("\nAll trajectories are collision-free.")

    trajectories = {
        robot_id: path_to_trajectory(grid, path)
        for robot_id, path in paths.items()
    }

    print("\nTrajectory statistics:")

    for robot_id, trajectory in trajectories.items():

        print(f"\nRobot {robot_id}")
        print(f"Movements: {len(trajectory) - 1}")
        print(f"Arrival time: {trajectory[-1][2]:.2f} s")
        print(f"Start: {trajectory[0]}")
        print(f"End: {trajectory[-1]}")

    return trajectories


# ==================================================
# 7. Run complete pipeline
# ==================================================

if __name__ == "__main__":

    print("Robot starting positions:")
    print(start_positions)

    print("\nCustomer positions:")
    print(customer_positions)

    print("\nDistance matrix (cm):")
    print(distance_matrix)

    # Step 1: Solve task assignment and visiting order
    robot_positions = main()

    # Step 2: Generate collision-free timed trajectories
    trajectories = run_path_planning(robot_positions)