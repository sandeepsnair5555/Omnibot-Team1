"""Simple Vehicles Routing Problem (VRP).

This is a sample using the routing library python wrapper to solve a VRP
problem.
A description of the problem can be found here:
http://en.wikipedia.org/wiki/Vehicle_routing_problem.

Positions are in metres; solver distances are integer centimetres.
"""

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp


import numpy as np
n_customers = 4
depot = np.array([0,0])

lower_bound = np.array([0, 0])
upper_bound = np.array([3, 2])
delta = 0.1

global_positon = np.random.randint(
    np.round(lower_bound / delta).astype(int),
    np.round(upper_bound / delta).astype(int) + 1,
    size=(n_customers, 2)
) * delta

global_positon = np.vstack((depot,global_positon))

distance_matrix = np.zeros((n_customers+1, n_customers+1), dtype=int)

for i in range(n_customers+1):
    for j in range(n_customers+1):
        distance_matrix[i, j] = round(
            np.linalg.norm(global_positon[i] - global_positon[j]) * 100
        )

print("Global positions (metres):", global_positon)
print("Distance matrix (centimetres):")
print(distance_matrix)



def create_data_model():
    
    data = {}
    data["distance_matrix"] = distance_matrix.tolist()
    data["positions"] = global_positon.tolist()
    data["num_vehicles"] = 4
    data["depot"] = 0
    data["demands"] = [0, 2, 1, 1, 1]
    data["vehicle_capacities"] = [2] * data["num_vehicles"]
    return data





def print_solution(data, manager, routing, solution):
    """Print routes and return each robot's ordered (x, y) matrix in metres."""
    print(f"Objective: {solution.ObjectiveValue()}")
    max_route_distance = 0
    robot_positions = {}
    for vehicle_id in range(data["num_vehicles"]):
        index = routing.Start(vehicle_id)
        plan_output = f"Route for vehicle {vehicle_id}:\n"
        route_distance = 0
        route_nodes = []
        while not routing.IsEnd(index):
            route_nodes.append(manager.IndexToNode(index))
            plan_output += f" {manager.IndexToNode(index)} -> "
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_distance += routing.GetArcCostForVehicle(
                previous_index, index, vehicle_id
            )
        plan_output += f"{manager.IndexToNode(index)}\n"
        route_nodes.append(manager.IndexToNode(index))
        robot_positions[vehicle_id] = np.array(
            [data["positions"][node] for node in route_nodes]
        )
        plan_output += f"Distance of the route: {route_distance / 100:.2f}m\n"
        print(plan_output)
        print(f"Robot {vehicle_id} positions (rows in visit order; columns x, y in metres):")
        print(robot_positions[vehicle_id])
        max_route_distance = max(route_distance, max_route_distance)
    print(f"Maximum of the route distances: {max_route_distance / 100:.2f}m")
    return robot_positions





def main():
    """Entry point of the program."""
    # Instantiate the data problem.
    data = create_data_model()

    # Create the routing index manager.
    manager = pywrapcp.RoutingIndexManager(
        len(data["distance_matrix"]), data["num_vehicles"], data["depot"]
    )

    # Create Routing Model.
    routing = pywrapcp.RoutingModel(manager)

    def demand_callback(from_index):
        """Returns the demand of the node."""
        # Convert from routing variable Index to demands NodeIndex.
        from_node = manager.IndexToNode(from_index)
        return data["demands"][from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        data["vehicle_capacities"],  # vehicle maximum capacities
        True,  # start cumul to zero
        "Capacity",
    )
    
    # Create and register a transit callback.
    def distance_callback(from_index, to_index):
        """Returns the distance between the two nodes."""
        # Convert from routing variable Index to distance matrix NodeIndex.
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return data["distance_matrix"][from_node][to_node]

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)

    # Define cost of each arc.
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Add Distance constraint.
    dimension_name = "Distance"
    routing.AddDimension(
        transit_callback_index,
        0,  # no slack
        3000,  # vehicle maximum travel distance: 3000 cm = 30 m
        True,  # start cumul to zero
        dimension_name,
    )
    distance_dimension = routing.GetDimensionOrDie(dimension_name)
    distance_dimension.SetGlobalSpanCostCoefficient(100)

    # Setting first solution heuristic.
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )

    # Solve the problem.
    solution = routing.SolveWithParameters(search_parameters)

    # Print solution on console.
    if solution:
        robot_positions = print_solution(data, manager, routing, solution)
    else:
        print("No solution found !")

    print("Robot positions 1:", robot_positions[0])
    print("Robot positions 2:", robot_positions[1])
    print("Robot positions 3:", robot_positions[2])
    print("Robot positions 4:", robot_positions[3])


if __name__ == "__main__":
    main()
