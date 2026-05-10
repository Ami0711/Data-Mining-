import sys
import random
import matplotlib.pyplot as plt

# Reading the input file 
def read_data(filepath):
    data = []
    try:
        with open(filepath, 'r') as file:
            for line in file:
                values = list(map(float, line.strip().split()))
                data.append(values[:-1])   # Exclude the last column i.e the class label
    except FileNotFoundError:
        raise FileNotFoundError(f"The file '{filepath}' was not found.")
    return data

# Define Initial Centroids using kmeans++
def select_initial_centroids(num_clusters, data):
    centroids = [random.choice(data)]
    for _ in range(1, num_clusters):
        # Calculate the minimum distance for each data point to any existing centroid
        distances = [min(calculate_distance(d, centroid) for centroid in centroids) for d in data]
        # Calculate probabilities proportionate to the square of the distance
        probabilities = [d ** 2 for d in distances]
        total = sum(probabilities)
        probabilities = [p / total for p in probabilities]
        # Generate cumulative probabilities manually
        cumulative_probabilities = []
        cumulative_sum = 0
        for p in probabilities:
            cumulative_sum += p
            cumulative_probabilities.append(cumulative_sum)
        # Select a new centroid based on the cumulative probabilities
        r = random.random()
        for i, cp in enumerate(cumulative_probabilities):
            if r < cp:
                centroids.append(data[i])
                break
    return centroids

# Calculate Euclidean Distance
def calculate_distance(point1, point2):
    return sum((p1 - p2) ** 2 for p1, p2 in zip(point1, point2)) ** 0.5

# Try to refactor this code
def define_clusters(data, centroids):
    clusters = [[] for _ in range(len(centroids))]
    for idx, point in enumerate(data):
        distances = [calculate_distance(point, centroid) for centroid in centroids]
        closest_centroid_idx = distances.index(min(distances))
        clusters[closest_centroid_idx].append(idx)
    return clusters

def update_centroids(data, clusters):
    new_centroids = []
    for cluster in clusters:
        if not cluster:
            continue
        centroid = [sum(data[idx][dim] for idx in cluster) / len(cluster) for dim in range(len(data[0]))]
        new_centroids.append(centroid)
    return new_centroids

# Computing Error
def compute_clustering_error(data, centroids, clusters):
    total_distance = 0
    for cluster, centroid in zip(clusters, centroids):
        for idx in cluster:
            total_distance += calculate_distance(data[idx], centroid)
    return total_distance / len(data)

# Defining k-means clustering algorithm
def perform_k_means(data, num_clusters, max_iterations=20):
    centroids = select_initial_centroids(num_clusters, data)
    for _ in range(max_iterations):
        clusters = define_clusters(data, centroids)
        new_centroids = update_centroids(data, clusters)
        if centroids == new_centroids:
            break
        centroids = new_centroids
    error = compute_clustering_error(data, centroids, clusters)
    return error

# Plot Error vs k Graph
def plot_cluster_errors(k_values, errors):
    plt.plot(k_values, errors, 'o-')
    plt.title('Clustering Error vs Number of Clusters')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Error')
    plt.xticks(k_values)
    plt.grid(True)
    plt.show()

def main():
    if len(sys.argv) != 2:
        print("Usage: python kmeans_script.py <data_file>")
        sys.exit(1)

    data = read_data(sys.argv[1])
    k_range = range(2, 11)
    errors = [perform_k_means(data, k) for k in k_range]

    for k, error in zip(k_range, errors):
        print(f'For k = {k} After 20 iterations: Error = {error:.4f}')

    plot_cluster_errors(k_range, errors)

if __name__ == "__main__":
    main()