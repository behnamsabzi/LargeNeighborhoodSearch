import random
import math

# -------------------------------
# Utility functions
# -------------------------------

def tour_length(tour, dist):
    """Compute total length of a closed tour."""
    total = 0.0
    n = len(tour)
    for i in range(n):
        a = tour[i]
        b = tour[(i + 1) % n]
        total += dist[a][b]
    return total


def nearest_neighbor_initial(dist, start=0):
    """Simple nearest neighbor heuristic to build an initial TSP tour."""
    n = len(dist)
    unvisited = set(range(n))
    tour = [start]
    unvisited.remove(start)

    current = start
    while unvisited:
        next_city = min(unvisited, key=lambda j: dist[current][j])
        tour.append(next_city)
        unvisited.remove(next_city)
        current = next_city

    return tour


# -------------------------------
# Destroy and repair operators
# -------------------------------

def destroy(tour, k):
    """
    Destroy operator: remove k random cities from the tour.
    Returns:
        partial_tour  - list of cities still in the tour (order preserved)
        removed_nodes - list of removed cities
    """
    n = len(tour)
    k = min(k, n - 1)  # keep at least one city

    # choose k distinct positions to remove
    positions = sorted(random.sample(range(n), k), reverse=True)
    removed_nodes = []

    partial_tour = tour[:]
    for pos in positions:
        removed_nodes.append(partial_tour.pop(pos))

    return partial_tour, removed_nodes


def best_insertion_position(partial_tour, city, dist):
    """Find the position to insert 'city' that minimizes increase in tour length."""
    if not partial_tour:
        return 0

    best_pos = 0
    best_cost_increase = math.inf
    m = len(partial_tour)

    for pos in range(m):
        a = partial_tour[pos]
        b = partial_tour[(pos + 1) % m]
        # original edge (a, b) is replaced by (a, city) + (city, b)
        cost_increase = dist[a][city] + dist[city][b] - dist[a][b]
        if cost_increase < best_cost_increase:
            best_cost_increase = cost_increase
            best_pos = pos + 1

    return best_pos


def repair(partial_tour, removed_nodes, dist):
    """
    Repair operator: greedily reinsert removed nodes using best insertion.
    """
    tour = partial_tour[:]
    for city in removed_nodes:
        pos = best_insertion_position(tour, city, dist)
        tour.insert(pos, city)
    return tour


# -------------------------------
# Large Neighborhood Search
# -------------------------------

def lns_tsp(dist, max_iter=1000, destroy_fraction=0.2, seed=None):
    """
    Basic LNS for TSP.
    dist: distance matrix (list of lists)
    max_iter: number of iterations
    destroy_fraction: fraction of nodes to destroy each iteration
    """
    if seed is not None:
        random.seed(seed)

    n = len(dist)

    # 1. Build initial solution
    current_tour = nearest_neighbor_initial(dist, start=0)
    current_cost = tour_length(current_tour, dist)

    best_tour = current_tour[:]
    best_cost = current_cost

    k = max(1, int(destroy_fraction * n))
    new_cost_hist = []
    current_cost_hist = []
    best_cost_hist = []
    for it in range(max_iter):
        # 2. Destroy
        partial_tour, removed_nodes = destroy(current_tour, k)

        # 3. Repair
        new_tour = repair(partial_tour, removed_nodes, dist)
        new_cost = tour_length(new_tour, dist)
        new_cost_hist.append(new_cost)
        # 4. Acceptance criterion (simple: accept if better)
        if new_cost < current_cost:
            current_tour = new_tour
            current_cost = new_cost
            current_cost_hist.append(current_cost)

            if new_cost < best_cost:
                best_tour = new_tour
                best_cost = new_cost
                best_cost_hist.append(best_cost)

        # (Optional) else: you could still accept with some probability
        # like in simulated annealing to escape local minima.

    return best_tour, best_cost,new_cost_hist, current_cost_hist, best_cost_hist


# -------------------------------
# Example usage
# -------------------------------

def example():
    # Create a random Euclidean TSP instance with 15 cities
    n = 100
    coords = [(random.random(), random.random()) for _ in range(n)]

    # Build distance matrix
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j:
                dist[i][j] = 0.0
            else:
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                dist[i][j] = math.hypot(dx, dy)

    best_tour, best_cost,new_cost_hist, current_cost_hist, best_cost_hist = lns_tsp(dist, max_iter=50000, destroy_fraction=0.6, seed=0)

    print("Best tour found:", best_tour)
    print("Best cost:", best_cost)
    return new_cost_hist, current_cost_hist, best_cost_hist


if __name__ == "__main__":
    new_cost_hist, current_cost_hist, best_cost_hist=example()
