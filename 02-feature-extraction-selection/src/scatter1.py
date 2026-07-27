#minimize the mixture-class scatter

import sys
import numpy as np

def main():
    # Check for correct number of command-line arguments
    if len(sys.argv) != 4:
        print("Usage: python3 scatter1.py datafile labelsfile outputfile")
        sys.exit(1)

    datafile = sys.argv[1]
    outputfile = sys.argv[3]

    # 1. Load data matrix X from CSV
    X = np.loadtxt(datafile, delimiter=',')

    # 2. Compute global mean vector
    mean_global = np.mean(X, axis=0)

    # 3. Compute mixture scatter matrix M
    M = np.zeros((X.shape[1], X.shape[1]))
    for i in range(X.shape[0]):
        diff = (X[i] - mean_global).reshape(-1, 1)  # column vector
        M += diff @ diff.T

    # 4. Eigen-decomposition of M
    eigenvalues, eigenvectors = np.linalg.eig(M)

    # 5. Select two eigenvectors with smallest eigenvalues
    idx = np.argsort(eigenvalues)[:2]
    W = eigenvectors[:, idx]  # 6. Projection matrix (m x 2)

    # 7. Compute projected data Z
    Z = X.dot(W)

    # 8. Save Z to outputfile as CSV with no header
    np.savetxt(outputfile, np.real(Z), delimiter=',')

if __name__ == "__main__":
    main()
