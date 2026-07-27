#maximize the ratio of between-class scatter and within-class scatter.

#!/usr/bin/env python3
import sys
import numpy as np

def load_array(path):
    # Try numeric load; accept CSV or whitespace
    try:
        return np.loadtxt(path, delimiter=',')
    except Exception:
        return np.loadtxt(path)

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 scatter8.py datafile labelsfile outputfile", file=sys.stderr)
        sys.exit(1)

    datafile, labelsfile, outputfile = sys.argv[1], sys.argv[2], sys.argv[3]

    # Load X and y
    X = load_array(datafile)
    y = load_array(labelsfile)

    # Ensure X is 2D and y is 1D
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y = np.asarray(y).reshape(-1)
    if y.ndim != 1:
        # If labelsfile is an n x 1 array, flatten
        y = y.ravel()

    n, d = X.shape
    if y.shape[0] != n:
        raise ValueError("Number of labels does not match number of rows in X")

    # Unique classes and indices
    classes, inv_idx = np.unique(y, return_inverse=True)
    # Overall mean
    mu = np.mean(X, axis=0)

    # Compute within-class scatter W and between-class scatter B
    W = np.zeros((d, d), dtype=float)
    B = np.zeros((d, d), dtype=float)

    for ci in range(classes.size):
        cls = classes[ci]
        idx = np.where(inv_idx == ci)[0]
        Xc = X[idx, :]
        nc = Xc.shape[0]
        if nc == 0:
            continue
        mu_c = np.mean(Xc, axis=0)
        # Centered
        Xc_centered = Xc - mu_c
        # Sum of outer products for class
        # Use matrix multiplication for efficiency: Xc_centered.T @ Xc_centered
        W += Xc_centered.T @ Xc_centered
        # Between-class
        diff = (mu_c - mu).reshape(d, 1)
        B += nc * (diff @ diff.T)

    # Regularize W
    epsilon = 1e-6
    W_reg = W + epsilon * np.eye(d)

    # Compute M = inv(W_reg) @ B
    try:
        W_reg_inv = np.linalg.inv(W_reg)
        M = W_reg_inv @ B
    except np.linalg.LinAlgError:
        # fallback to pseudo-inverse if inversion fails
        W_reg_inv = np.linalg.pinv(W_reg)
        M = W_reg_inv @ B

    # Eigen-decompose M
    eigvals, eigvecs = np.linalg.eig(M)
    # Keep real parts if close to real
    eigvals = np.real_if_close(eigvals, tol=1e6)
    eigvecs = np.real_if_close(eigvecs, tol=1e6)

    # Sort eigenvalues descending by real part
    # Use argsort on real part; largest first
    order = np.argsort(np.real(eigvals))[::-1]
    top2 = order[:2]
    Wproj = eigvecs[:, top2]  # d x 2

    # Project X
    Z = X @ Wproj  # n x 2

    # Ensure real output (drop tiny imaginary parts if any)
    if np.iscomplexobj(Z):
        Z = np.real_if_close(Z, tol=1e6).astype(float)

    # Save Z to outputfile as CSV, no header
    np.savetxt(outputfile, Z, delimiter=",", fmt="%.10f")

if __name__ == "__main__":
    main()
