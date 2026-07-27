import sys
import numpy as np

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 ncut.py W.csv labels.csv")
        sys.exit(1)

    # Read inputs
    W = np.loadtxt(sys.argv[1], delimiter=',')      # Weight matrix
    labels = np.loadtxt(sys.argv[2], delimiter=',', dtype=int)  # Cluster labels

    n = W.shape[0]
    assert W.shape[1] == n, "W must be a square matrix"
    assert labels.shape[0] == n, "labels length must match number of nodes"

    # Compute degree for each node
    d = W.sum(axis=1)  # d_i = sum_j W[i,j]

    # Find unique clusters
    clusters = np.unique(labels)
    ncut_value = 0.0

    for c in clusters:
        A_t = np.where(labels == c)[0]               # indices of nodes in cluster
        A_t_complement = np.where(labels != c)[0]   # indices not in cluster

        # cut(A_t, A_t_complement) = sum_{i in A_t, j not in A_t} W[i,j]
        cut = W[np.ix_(A_t, A_t_complement)].sum()

        # assoc(A_t, V) = sum_{i in A_t} d_i
        assoc = d[A_t].sum()

        ncut_value += cut / assoc

    # Print NCut value
    print(ncut_value)

if __name__ == "__main__":
    main()
