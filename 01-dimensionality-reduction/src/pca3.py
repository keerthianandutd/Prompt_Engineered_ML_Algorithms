#!/usr/bin/env python3
import sys
import numpy as np

def main():
    # Check command-line arguments
    if len(sys.argv) != 3:
        print("Usage: python3 pca3.py <input_file> <output_file>")
        return

    input_file, output_file = sys.argv[1], sys.argv[2]

    # Read CSV input file
    try:
        data = np.loadtxt(input_file, delimiter=",", dtype=float)
    except Exception as e:
        print(f"Error: Unable to read input file '{input_file}'. {e}")
        return

    # Validate data shape
    if data.ndim != 2:
        print("Error: Input data must be a 2D numeric matrix.")
        return

    # Normalize each row vector to unit length
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    norms[norms == 0] = 1  # prevent division by zero
    X_hat = data / norms

    # Compute mean of normalized rows and center the data
    mu_hat = np.mean(X_hat, axis=0)
    Xc = X_hat - mu_hat

    # Compute covariance-like matrix
    C = Xc.T @ Xc

    # Eigen decomposition
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(C)
    except np.linalg.LinAlgError as e:
        print(f"Error: Eigen decomposition failed. {e}")
        return

    # Sort eigenvalues and eigenvectors in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    V_top2 = eigenvectors[:, :2]

    # Project data onto top 2 principal components
    Y = Xc @ V_top2

    # Ensure the output has 2 columns
    if Y.shape[1] != 2:
        print("Error: Output does not have exactly 2 columns.")
        return

    # Save result to output file
    try:
        np.savetxt(output_file, Y, delimiter=",", fmt="%.6f")
    except Exception as e:
        print(f"Error: Unable to write output file '{output_file}'. {e}")
        return


if __name__ == "__main__":
    main()
