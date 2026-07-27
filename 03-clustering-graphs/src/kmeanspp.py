#!/usr/bin/env python3
import sys
import numpy as np


# ------------------------------------------------------------
# k-means++ initialization
# ------------------------------------------------------------
def kmeans_pp_init(X, k, rng):
    n, m = X.shape
    centers = np.empty((k, m))

    # 1. Choose first center uniformly at random
    first_idx = rng.integers(n)
    centers[0] = X[first_idx]

    # 2. Choose each subsequent center with probability ∝ d_i
    for j in range(1, k):
        # compute squared dist of each point to nearest existing center
        diff = X[:, None, :] - centers[:j][None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        d = np.min(dist_sq, axis=1)

        # probabilities
        probs = d / np.sum(d)

        # choose next center
        next_idx = rng.choice(n, p=probs)
        centers[j] = X[next_idx]

    return centers


# ------------------------------------------------------------
# Assign each point to nearest center
# ------------------------------------------------------------
def assign_points(X, centers):
    diff = X[:, None, :] - centers[None, :, :]
    dist_sq = np.sum(diff * diff, axis=2)
    return np.argmin(dist_sq, axis=1)


# ------------------------------------------------------------
# Recompute new centers
# ------------------------------------------------------------
def recompute_centers(X, labels, k):
    m = X.shape[1]
    new_centers = np.zeros((k, m))
    for j in range(k):
        pts = X[labels == j]
        if len(pts) > 0:
            new_centers[j] = pts.mean(axis=0)
        else:
            new_centers[j] = np.nan  # empty cluster
    return new_centers


# ------------------------------------------------------------
# Quantization error
# ------------------------------------------------------------
def quantization_error(X, centers, labels):
    diff = X - centers[labels]
    return np.sum(np.sum(diff * diff, axis=1))


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    if len(sys.argv) != 5:
        print("Usage: python3 kmeanspp.py data.csv k r output.txt")
        sys.exit(1)

    data_file = sys.argv[1]
    k = int(sys.argv[2])
    r = int(sys.argv[3])
    output_file = sys.argv[4]

    # load data
    X = np.loadtxt(data_file, delimiter=",")
    n, m = X.shape

    # fixed seed
    rng = np.random.default_rng(34)

    best_error = float("inf")
    best_labels = None

    # --------------------------------------------------------
    # Multiple restarts
    # --------------------------------------------------------
    for _ in range(r):
        centers = kmeans_pp_init(X, k, rng)

        # Lloyd's iterations
        while True:
            labels = assign_points(X, centers)
            new_centers = recompute_centers(X, labels, k)

            # handle empty clusters
            mask = np.isnan(new_centers).any(axis=1)
            new_centers[mask] = centers[mask]

            if np.allclose(new_centers, centers):
                break

            centers = new_centers

        # quantization error
        E = quantization_error(X, centers, labels)

        if E < best_error:
            best_error = E
            best_labels = labels.copy()

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------
    # print ONLY the quantization error
    print(best_error)

    # write labels
    with open(output_file, "w") as f:
        f.write(",".join(str(int(x)) for x in best_labels))


if __name__ == "__main__":
    main()
