#maximize the mixture-class scatter

#!/usr/bin/env python3
import sys
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 scatter2.py datafile labelsfile outputfile")
        sys.exit(1)

    datafile = sys.argv[1]
    # labelsfile is ignored
    outputfile = sys.argv[3]

    # Step 1: Load X
    X = np.loadtxt(datafile, delimiter=',')

    # Step 2: Compute global mean
    mean_global = np.mean(X, axis=0)

    # Step 3: Compute mixture scatter matrix M
    M = np.zeros((X.shape[1], X.shape[1]))
    for i in range(X.shape[0]):
        diff = (X[i] - mean_global).reshape(-1, 1)
        M += diff @ diff.T  # Outer product

    # Step 4: Eigen-decompose M
    eigvals, eigvecs = np.linalg.eigh(M)  # Use eigh for symmetric matrices

    # Step 5: Select two eigenvectors with largest eigenvalues
    idx = np.argsort(eigvals)[::-1]  # Descending order
    top2_vecs = eigvecs[:, idx[:2]]

    # Step 6: Make W (m by 2) with those eigenvectors
    W = top2_vecs

    # Step 7: Compute Z = X dot W
    Z = X @ W

    # Step 8: Save Z as CSV
    np.savetxt(outputfile, Z, delimiter=',')

if __name__ == "__main__":
    main()
