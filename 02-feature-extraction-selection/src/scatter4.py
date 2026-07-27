#maximize the within-class scatter

#!/usr/bin/env python3
import sys
import numpy as np

def load_csv_numeric(path):
    return np.loadtxt(path, delimiter=",")

def main():
    if len(sys.argv) != 4:
        sys.exit(1)

    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]

    # 1. Load X (n × m)
    X = load_csv_numeric(datafile)
    # 2. Load y (n)
    y = load_csv_numeric(labelsfile).astype(int)

    # 3. Compute within-class scatter W
    n, m = X.shape
    W = np.zeros((m, m))

    classes = np.unique(y)
    for c in classes:
        Xc = X[y == c]
        mean_c = np.mean(Xc, axis=0)
        # class scatter
        Sc = np.zeros((m, m))
        for row in Xc:
            diff = row - mean_c
            Sc += np.outer(diff, diff)
        W += Sc

    # 4. Eigen-decomposition of W
    eigvals, eigvecs = np.linalg.eig(W)

    # Convert tiny imaginary parts
    eigvals = np.real(eigvals)
    eigvecs = np.real(eigvecs)

    # 5. Select two eigenvectors with largest eigenvalues
    idx = np.argsort(eigvals)[::-1]   # descending
    top2 = idx[:2]
    projection_matrix = eigvecs[:, top2]  # m × 2

    # 6. Z = X dot P  (n × 2)
    Z = X.dot(projection_matrix)
    Z = np.real(Z)

    # 7. Save CSV with NO header
    np.savetxt(outputfile, Z, delimiter=",")

if __name__ == "__main__":
    main()
