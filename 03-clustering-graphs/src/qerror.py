# qerror.py
import sys
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 qerror.py data.csv labels.csv")
        sys.exit(1)

    data_file = sys.argv[1]
    labels_file = sys.argv[2]

    # Load data matrix (n × m) and cluster labels (n)
    X = np.loadtxt(data_file, delimiter=',')
    labels = np.loadtxt(labels_file, delimiter=',').astype(int)

    # Number of clusters
    k = labels.max() + 1  # assumes labels are 0..k-1

    # Compute cluster means u_j
    means = np.zeros((k, X.shape[1]))
    for j in range(k):
        cluster_points = X[labels == j]
        if cluster_points.shape[0] > 0:
            means[j] = np.mean(cluster_points, axis=0)

    # Compute quantization error: E = Σ || x_i - u_{c(i)} ||^2
    diffs = X - means[labels]  # broadcast means according to cluster labels
    E = np.sum(diffs ** 2)

    # Print only the final error value
    print(E)

if __name__ == "__main__":
    main()
