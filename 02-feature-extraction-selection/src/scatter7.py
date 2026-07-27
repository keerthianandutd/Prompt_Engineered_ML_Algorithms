#!/usr/bin/env python3
import sys
import numpy as np

def load_data(datafile, labelsfile):
    """Load data matrix X and label vector y from CSV files."""
    X = np.loadtxt(datafile, delimiter=",")
    y = np.loadtxt(labelsfile, delimiter=",")
    return X, y

def compute_scatter_matrices(X, y):
    """Compute within-class scatter matrix W and between-class scatter B."""
    classes = np.unique(y)
    n, m = X.shape

    # Global mean
    mu = np.mean(X, axis=0)

    # Initialize W and B
    W = np.zeros((m, m))
    B = np.zeros((m, m))

    # Compute class means and scatter matrices
    for c in classes:
        Xc = X[y == c]
        nc = Xc.shape[0]
        mu_c = np.mean(Xc, axis=0)

        # Within-class scatter
        diffs = Xc - mu_c
        W += diffs.T @ diffs

        # Between-class scatter
        mean_diff = (mu_c - mu).reshape(m, 1)
        B += nc * (mean_diff @ mean_diff.T)

    return W, B

def solve_generalized_eig(B, W):
    """Solve the generalized eigenvalue problem B v = λ W v."""
    # Use NumPy's generalized eigenvalue solver
    eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(W) @ B)

    # Convert to real values
    eigvals = np.real(eigvals)
    eigvecs = np.real(eigvecs)

    return eigvals, eigvecs

def select_smallest_eigenvectors(eigvals, eigvecs, k=2):
    """Select eigenvectors associated with the k smallest eigenvalues."""
    idx = np.argsort(eigvals)[:k]
    return eigvecs[:, idx]

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 scatter7.py datafile labelsfile outputfile")
        sys.exit(1)

    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]

    # Load data
    X, y = load_data(datafile, labelsfile)

    # Compute scatter matrices
    W, B = compute_scatter_matrices(X, y)

    # Solve generalized eigenvalue problem
    eigvals, eigvecs = solve_generalized_eig(B, W)

    # Choose eigenvectors for smallest eigenvalues
    P = select_smallest_eigenvectors(eigvals, eigvecs, k=2)

    # Project data
    X_proj = X @ P

    # Save output
    np.savetxt(outputfile, X_proj, delimiter=",", fmt="%.10f")

if __name__ == "__main__":
    main()
