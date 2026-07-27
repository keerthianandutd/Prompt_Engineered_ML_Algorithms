#!/usr/bin/env python3
import sys
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 graph.py data.csv sigma output.csv")
        sys.exit(1)

    data_file = sys.argv[1]
    sigma = float(sys.argv[2])
    out_file = sys.argv[3]

    # Load n×m data matrix
    X = np.loadtxt(data_file, delimiter=",")
    # Ensure 2D (in case data has one sample)
    X = np.atleast_2d(X)

    # Number of samples
    n = X.shape[0]

    # Compute squared Euclidean distances:
    # ||x_i - x_j||^2 = (x_i·x_i) + (x_j·x_j) – 2 x_i·x_j
    sq_norms = np.sum(X * X, axis=1)
    dists_sq = sq_norms[:, None] + sq_norms[None, :] - 2 * (X @ X.T)

    # Convert squared distances to Gaussian weights
    W = np.exp(-dists_sq / (2 * sigma * sigma))

    # Set diagonal w_ii = 0
    np.fill_diagonal(W, 0.0)

    # Save full matrix
    np.savetxt(out_file, W, delimiter=",")

if __name__ == "__main__":
    main()
