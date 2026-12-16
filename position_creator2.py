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

distance_matrix = np.zeros((n_customers+1,n_customers+1))

distance_matrix = np.zeros((n_customers+1, n_customers+1), dtype=int)

for i in range(n_customers+1):
    for j in range(n_customers+1):
        distance_matrix[i, j] = round(
            np.linalg.norm(global_positon[i] - global_positon[j]) * 100
        )

print("Global positions (metres):", global_positon)
print("Distance matrix (centimetres):")
print(distance_matrix)