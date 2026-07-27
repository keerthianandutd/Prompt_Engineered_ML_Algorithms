# maximize the between-class scatter

#!/usr/bin/env python3
import sys
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 scatter6.py datafile labelsfile outputfile")
        sys.exit(1)

    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]

    # Step 1: Load X and y
    X = np.loadtxt(datafile, delimiter=',')
    y = np.loadtxt(labelsfile, delimiter=',', dtype=int)

    # Step 2: Compute global mean and class means
    global_mean = np.mean(X, axis=0)
    classes = np.unique(y)
    class_means = {cls: np.mean(X[y == cls], axis=0) for cls in classes}

    # Step 3: Compute between-class scatter matrix B
    B = np.zeros((X.shape[1], X.shape[1]))
    for cls in classes:
        n_k = np.sum(y == cls)
        mean_diff = (class_means[cls] - global_mean).reshape(-1, 1)
        B += n_k * (mean_diff @ mean_diff.T)

    # Step 4: Eigen-decompose B
    eigvals, eigvecs = np.linalg.eigh(B)

    # Step 5: Select two eigenvectors with the largest eigenvalues
    top_indices = np.argsort(eigvals)[-2:][::-1]
    W = eigvecs[:, top_indices]

    # Step 6: Compute Z = X dot W
    Z = X @ W

    # Step 7: Save Z as n by 2 CSV
    np.savetxt(outputfile, Z, delimiter=',')

if __name__ == "__main__":
    main()
