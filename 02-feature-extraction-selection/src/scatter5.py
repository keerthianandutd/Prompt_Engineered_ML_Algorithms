#!/usr/bin/env python3
import sys
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 scatter5.py data_file labels_file output_file")
        sys.exit(1)

    data_file = sys.argv[1]
    labels_file = sys.argv[2]
    output_file = sys.argv[3]

    # 1 & 2. Load data and labels
    X = np.loadtxt(data_file, delimiter=",")
    y = np.loadtxt(labels_file, delimiter=",")
    y = y.astype(float)   # ensure numeric labels

    n, m = X.shape

    # 3. Compute overall mean
    overall_mean = np.mean(X, axis=0)

    # 4 & 5. Compute between-class scatter B
    classes = np.unique(y)
    B = np.zeros((m, m))

    for cls in classes:
        idx = np.where(y == cls)[0]
        Xc = X[idx]
        n_j = Xc.shape[0]
        mu_j = np.mean(Xc, axis=0)

        diff = (mu_j - overall_mean).reshape(m, 1)
        B_j = n_j * (diff @ diff.T)
        B += B_j

    # 6. Eigen decomposition of B
    eigvals, eigvecs = np.linalg.eigh(B)

    # 7. Select eigenvectors with SMALLEST eigenvalues (minimize scatter)
    idx_small = np.argsort(eigvals)[:2]
    W = eigvecs[:, idx_small]   # m × 2

    # 8. Project X onto selected eigenvectors
    X_proj = X @ W              # n × 2

    # 9. Save result
    np.savetxt(output_file, X_proj, delimiter=",", fmt="%.6f")

if __name__ == "__main__":
    main()
