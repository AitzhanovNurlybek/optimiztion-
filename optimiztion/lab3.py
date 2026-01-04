import math
import random
import csv
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple
import time


@dataclass
class SimulatedAnnealingParams:
    """Configuration for Simulated Annealing algorithm"""
    initial_temperature: float = 500.0
    cooling_rate: float = 0.9995
    iterations_per_temp: int = 12000
    min_temperature: float = 0.0001
    max_total_iterations: int = 800_000


@dataclass
class IteratedLocalSearchParams:
    """Configuration for Iterated Local Search"""
    max_iterations: int = 1500
    early_stopping_patience: int = 150


# GEOMETRY & DISTANCE

def get_euclidean_distance(x1: float, y1: float, x2: float, y2: float) -> int:
    """Calculate Euclidean distance (EUC_2D), rounded to integer."""
    return int(round(math.hypot(x1 - x2, y1 - y2)))


def generate_distance_matrix(cities_x: List[float], cities_y: List[float]) -> List[List[int]]:
    """Build complete distance matrix for all city pairs."""
    n = len(cities_x)
    dist_matrix = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            dist_matrix[i][j] = get_euclidean_distance(
                cities_x[i], cities_y[i],
                cities_x[j], cities_y[j]
            )
    return dist_matrix


#TOUR OPERATIONS

def compute_total_tour_length(tour: List[int], dist_matrix: List[List[int]]) -> int:
    """
    Calculate total tour length.
    tour: list of city indices (1-based, as in input file)
    dist_matrix: [i][j] for cities (0-based indexing)
    """
    total_dist = 0
    n = len(tour)
    for i in range(n):
        current_city = tour[i] - 1  # convert to 0-based
        next_city = tour[(i + 1) % n] - 1
        total_dist += dist_matrix[current_city][next_city]
    return total_dist


def apply_two_opt_move(tour: List[int], pos_i: int, pos_k: int) -> List[int]:
    """
    2-opt move: reverse segment [i, k] in tour.
    Returns modified tour.
    """
    new_tour = tour[:]
    i_min, i_max = min(pos_i, pos_k), max(pos_i, pos_k)
    new_tour[i_min:i_max+1] = reversed(new_tour[i_min:i_max+1])
    return new_tour


def run_local_search_2opt(tour: List[int], dist_matrix: List[List[int]]) -> List[int]:
    """
    Full 2-opt local search until no improvement found.
    """
    improved = True
    current_tour = tour[:]
    current_length = compute_total_tour_length(current_tour, dist_matrix)
    n = len(current_tour)

    while improved:
        improved = False
        for i in range(n - 1):
            for k in range(i + 1, n):
                candidate_tour = apply_two_opt_move(current_tour, i, k)
                candidate_length = compute_total_tour_length(candidate_tour, dist_matrix)
                
                if candidate_length < current_length:
                    current_tour = candidate_tour
                    current_length = candidate_length
                    improved = True

    return current_tour


def apply_double_bridge_kick(tour: List[int]) -> List[int]:
    """
    Double-bridge move: 4-cut perturbation.
    Useful for escaping local optima.
    Rearranges: [s0, s2, s1, s3, s4]
    """
    n = len(tour)
    if n < 8:
        return tour[:]

    new_tour = tour[:]
    cuts = sorted(random.randrange(n) for _ in range(4))
    a, b, c, d = cuts

    segment_0 = new_tour[:a]
    segment_1 = new_tour[a:b]
    segment_2 = new_tour[b:c]
    segment_3 = new_tour[c:d]
    segment_4 = new_tour[d:]

    result = segment_0 + segment_2 + segment_1 + segment_3 + segment_4
    return result


def build_nearest_neighbor_tour(start_city_idx: int, dist_matrix: List[List[int]]) -> List[int]:
    """
    Construct tour using Nearest Neighbor heuristic.
    start_city_idx: 0-based city index
    Returns: tour with 1-based city indices
    """
    n = len(dist_matrix)
    tour = []
    visited = [False] * n

    current = start_city_idx
    tour.append(current + 1)  # convert to 1-based
    visited[current] = True

    for _ in range(n - 1):
        nearest = None
        nearest_distance = float("inf")
        
        for j in range(n):
            if not visited[j] and dist_matrix[current][j] < nearest_distance:
                nearest_distance = dist_matrix[current][j]
                nearest = j
        
        current = nearest
        visited[current] = True
        tour.append(current + 1)  # convert to 1-based

    return tour


def create_random_tour(num_cities: int) -> List[int]:
    """Generate random tour (1-based indices)."""
    tour = list(range(1, num_cities + 1))
    random.shuffle(tour)
    return tour


# FILE I/O 

def load_tsp_from_file(filepath: str) -> Tuple[List[float], List[float]]:
    """
    Read TSP file in standard format.
    Extracts x,y coordinates.
    Returns: (cities_x, cities_y)
    """
    cities_x = []
    cities_y = []

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or not line[0].isdigit():
                    continue
                
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        x = float(parts[1])
                        y = float(parts[2])
                        cities_x.append(x)
                        cities_y.append(y)
                    except ValueError:
                        continue
    except OSError as e:
        print(f"Error reading file: {e}")
        raise

    if len(cities_x) == 0:
        raise ValueError("No cities found in file")

    return cities_x, cities_y


def write_sa_progress_log(history: List[Tuple], filename: str = "sa_progress.csv"):
    """Save SA optimization history to CSV."""
    if not history:
        return
    
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "best_score", "current_score", "temperature"])
        writer.writerows(history)


def write_best_tour_coordinates(tour: List[int], cities_x: List[float], cities_y: List[float], 
                               filename: str = "best_route.csv"):
    """Save best tour coordinates to CSV."""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        
        for city_idx in tour:
            idx = city_idx - 1  # convert to 0-based
            writer.writerow([cities_x[idx], cities_y[idx]])
        
        # close the tour
        first_idx = tour[0] - 1
        writer.writerow([cities_x[first_idx], cities_y[first_idx]])


# VISUALIZATION

def display_tour_map(cities_x: List[float], cities_y: List[float], tour: List[int], 
                    title: str = "Tour Visualization"):
    """Visualize TSP tour."""
    tour_x = [cities_x[city - 1] for city in tour] + [cities_x[tour[0] - 1]]
    tour_y = [cities_y[city - 1] for city in tour] + [cities_y[tour[0] - 1]]

    plt.figure(figsize=(10, 10))
    plt.plot(tour_x, tour_y, marker='o', markersize=3, linewidth=0.8, color='green')
    plt.scatter(cities_x, cities_y, s=20, color='red', alpha=0.5, label='Cities')
    plt.title(title, fontsize=14)
    plt.xlabel('X coordinate')
    plt.ylabel('Y coordinate')
    plt.legend()
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def display_convergence_charts(sa_history: List[Tuple]):
    """Plot SA convergence: best and current score vs iteration."""
    if not sa_history:
        print("No SA history to plot")
        return

    iterations = [h[0] for h in sa_history]
    best_scores = [h[1] for h in sa_history]
    current_scores = [h[2] for h in sa_history]
    temperatures = [h[3] for h in sa_history]

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))

    # Plot 1: Tour length vs iteration
    axes[0].plot(iterations, best_scores, label='Best Score', linewidth=2, color='green')
    axes[0].plot(iterations, current_scores, label='Current Score', alpha=0.6, color='orange')
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Tour Length')
    axes[0].set_title('Simulated Annealing: Solution Quality')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Temperature vs iteration
    axes[1].plot(iterations, temperatures, label='Temperature', linewidth=2, color='red')
    axes[1].set_xlabel('Iteration')
    axes[1].set_ylabel('Temperature')
    axes[1].set_title('Cooling Schedule')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# ========== OPTIMIZATION ALGORITHMS ==========

def optimize_with_multistart_local_search(num_cities: int, dist_matrix: List[List[int]], 
                                          num_nn_attempts: int = 50, num_random_attempts: int = 50) -> Tuple[List[int], int]:
    """
    Phase 1: Multi-start Nearest Neighbor and random tours with 2-opt improvement.
    Returns: (best_tour, best_length)
    """
    print("\nPhase 1: Multi-start Local Search")

    best_tour = None
    best_length = float("inf")

    print(f"Running {num_nn_attempts} nearest neighbor starts...")
    for start_idx in range(num_nn_attempts):
        start_city = start_idx % num_cities
        tour = build_nearest_neighbor_tour(start_city, dist_matrix)
        tour = run_local_search_2opt(tour, dist_matrix)
        length = compute_total_tour_length(tour, dist_matrix)

        if length < best_length:
            best_length = length
            best_tour = tour

        if (start_idx + 1) % 10 == 0:
            print(f"  NN {start_idx + 1}: {length}")

    print(f"Running {num_random_attempts} random starts...")
    for start_idx in range(num_random_attempts):
        tour = create_random_tour(num_cities)
        tour = run_local_search_2opt(tour, dist_matrix)
        length = compute_total_tour_length(tour, dist_matrix)

        if length < best_length:
            best_length = length
            best_tour = tour

        if (start_idx + 1) % 10 == 0:
            print(f"  Random {start_idx + 1}: {length}")

    print(f"Best found: {best_length}\n")
    return best_tour, best_length


def optimize_with_iterated_local_search(tour: List[int], dist_matrix: List[List[int]], 
                                       optimal_length: float, target_length: int,
                                       config: IteratedLocalSearchParams = IteratedLocalSearchParams()) -> Tuple[List[int], int, bool]:
    """
    Phase 2: Iterated Local Search with double-bridge kicks.
    Returns: (best_tour, best_length, reached_target)
    """
    print("\nPhase 2: Iterated Local Search")

    best_tour = tour[:]
    best_length = compute_total_tour_length(best_tour, dist_matrix)
    current_tour = best_tour[:]
    current_length = best_length
    no_improvement_count = 0

    for iteration in range(config.max_iterations):
        # Perturbation: double-bridge kick
        kicked_tour = apply_double_bridge_kick(current_tour)
        
        # Local improvement: 2-opt
        improved_tour = run_local_search_2opt(kicked_tour, dist_matrix)
        improved_length = compute_total_tour_length(improved_tour, dist_matrix)

        # Accept if better than current
        if improved_length < current_length:
            current_tour = improved_tour
            current_length = improved_length
            no_improvement_count = 0
        else:
            no_improvement_count += 1

        # Update global best
        if improved_length < best_length:
            best_length = improved_length
            best_tour = improved_tour

        if (iteration + 1) % 100 == 0:
            error = (best_length - optimal_length) / optimal_length * 100
            print(f"  Iteration {iteration + 1}: best = {best_length}, error = {error:.3f}%")

        # Early stopping
        if no_improvement_count >= config.early_stopping_patience:
            print(f"No improvement for {config.early_stopping_patience} iterations, stopping")
            break

        # Target reached
        if best_length <= target_length:
            print(f"Target reached: {best_length} <= {target_length}")
            return best_tour, best_length, True

    print(f"Best after phase 2: {best_length}\n")
    return best_tour, best_length, False


def optimize_with_simulated_annealing(tour: List[int], dist_matrix: List[List[int]],
                                     optimal_length: float, target_length: int,
                                     config: SimulatedAnnealingParams = SimulatedAnnealingParams()) -> Tuple[List[int], int, List]:
    """
    Phase 3: Simulated Annealing for fine-tuning.
    Returns: (best_tour, best_length, sa_history)
    """
    print("\nPhase 3: Simulated Annealing")

    num_cities = len(tour)
    current_tour = tour[:]
    current_length = compute_total_tour_length(current_tour, dist_matrix)
    
    best_tour = current_tour[:]
    best_length = current_length
    
    temperature = config.initial_temperature
    iteration = 0
    sa_history = []
    accepted_worse = 0
    total_moves = 0

    print(f"Starting temperature: {temperature}")
    print(f"Cooling rate: {config.cooling_rate}")
    print(f"Target: {target_length}\n")

    while temperature > config.min_temperature and iteration < config.max_total_iterations:
        for _ in range(config.iterations_per_temp):
            iteration += 1
            total_moves += 1

            # Random 2-opt move
            i = random.randrange(num_cities)
            j = random.randrange(num_cities)
            while i == j:
                j = random.randrange(num_cities)

            candidate_tour = apply_two_opt_move(current_tour, i, j)
            candidate_length = compute_total_tour_length(candidate_tour, dist_matrix)

            # Metropolis criterion
            delta = candidate_length - current_length

            if delta <= 0:
                # Accept improvement
                current_tour = candidate_tour
                current_length = candidate_length
            else:
                # Accept worse solution with probability
                acceptance_prob = math.exp(-delta / temperature)
                if random.random() < acceptance_prob:
                    current_tour = candidate_tour
                    current_length = candidate_length
                    accepted_worse += 1

            # Update best solution
            if current_length < best_length:
                best_tour = current_tour[:]
                best_length = current_length

            # Log progress
            if iteration % 3000 == 0:
                error = (best_length - optimal_length) / optimal_length * 100
                acceptance_rate = (accepted_worse / total_moves) * 100
                sa_history.append((iteration, best_length, current_length, temperature))
                print(f"  Step {iteration}: T={temperature:.4f}, best={best_length}, error={error:.3f}%, accept={acceptance_rate:.1f}%")

            # Check if target reached
            if best_length <= target_length:
                print(f"\nTarget reached: {best_length} <= {target_length}")
                return best_tour, best_length, sa_history

        # Cool down
        temperature *= config.cooling_rate

    print(f"\nSimulated annealing finished. Best: {best_length}\n")
    return best_tour, best_length, sa_history


# MAIN PIPELINE

def execute_tsp_optimization():
    """Main optimization pipeline for TSP."""
    random.seed(int(time.time()))
    
    print("\nTSP Solver - Multi-Phase Optimization\n")

    # CONFIGURATION
    filepath = r"C:\Users\Aitzh\OneDrive\Рабочий стол\optimiztion\qa194.tsp"
    optimal_solution = 9352.0
    target_margin = 0.01  # 1%
    target_length = int(optimal_solution * (1 + target_margin) + 0.5)

    # READ DATA
    print(f"Reading file: {filepath}")
    try:
        cities_x, cities_y = load_tsp_from_file(filepath)
    except Exception as e:
        print(f"Error: {e}")
        return

    num_cities = len(cities_x)
    print(f"Loaded {num_cities} cities")
    print(f"Target: <= {target_length} (1% of {optimal_solution})\n")

    # BUILD DISTANCE MATRIX
    print("Building distance matrix...")
    dist_matrix = generate_distance_matrix(cities_x, cities_y)
    print("Done\n")

    #PHASE 1: Multi-Start Local Search
    best_tour, best_length = optimize_with_multistart_local_search(num_cities, dist_matrix, 
                                                                     num_nn_attempts=50, num_random_attempts=50)

    # PHASE 2: Iterated Local Search
    if best_length > target_length:
        ils_config = IteratedLocalSearchParams(max_iterations=1500, early_stopping_patience=150)
        best_tour, best_length, reached_target = optimize_with_iterated_local_search(
            best_tour, dist_matrix, optimal_solution, target_length, ils_config
        )
    else:
        reached_target = True

    # PHASE 3: Simulated Annealing
    sa_history = []
    if not reached_target:
        sa_config = SimulatedAnnealingParams(
            initial_temperature=500.0,
            cooling_rate=0.9995,
            iterations_per_temp=12000,
            min_temperature=0.0001,
            max_total_iterations=800_000
        )
        best_tour, best_length, sa_history = optimize_with_simulated_annealing(
            best_tour, dist_matrix, optimal_solution, target_length, sa_config
        )

    # RESULTS 
    print("Results:") 

    error_percent = (best_length - optimal_solution) / optimal_solution * 100
    status = "SUCCESS" if best_length <= target_length else "NOT REACHED"

    print(f"Best tour length:  {best_length}")
    print(f"Optimal:           {optimal_solution}")
    print(f"Target (1%):       {target_length}")
    print(f"Error:             {error_percent:.4f}%")
    print(f"Status:            {status}")
    print(f"\nFull Tour:")
    print(','.join(map(str, best_tour)))

    # SAVE RESULTS 
    print("\nSaving results...")
    write_best_tour_coordinates(best_tour, cities_x, cities_y, "best_route.csv")
    print("Saved to best_route.csv")

    write_sa_progress_log(sa_history, "sa_progress.csv")
    if sa_history:
        print("Saved to sa_progress.csv")

    # VISUALIZATION
    print("\nGenerating visualizations...")
    display_tour_map(cities_x, cities_y, best_tour, title=f"Best Tour (Length: {best_length}, Error: {error_percent:.3f}%)")
    if sa_history:
        display_convergence_charts(sa_history)

    print("Done\n")


if __name__ == "__main__":
    execute_tsp_optimization()