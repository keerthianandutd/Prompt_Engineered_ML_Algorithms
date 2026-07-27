#!/usr/bin/env python3
import sys
import numpy as np

def main():
    # Check for correct number of command-line arguments
    if len(sys.argv) != 3:
        print("Usage: python pca2.py <input_file> <output_file>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    try:
        # Load dataset from CSV (comma-separated)
        X = np.loadtxt(input_file, delimiter=',', dtype=float)
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.")
        sys.exit(1)
    except ValueError:
        print(f"Error: Could not parse data in '{input_file}'. Ensure it's numeric and comma-separated.")
        sys.exit(1)

    # Ensure X is 2D (n samples × m features)
    if X.ndim == 1:
        X = X.reshape(-1, 1)

    # Step 1: Mean subtraction
    mean_vec = np.mean(X, axis=0)
    Xc = X - mean_vec

    # Step 2: Covariance-like matrix (not divided by n)
    C = Xc.T @ Xc

    # Step 3: Eigen decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(C)

    # Step 4: Sort eigenvalues (descending)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    # Step 5: Select top 2 eigenvectors
    V_top2 = eigenvectors[:, :2]

    # Step 6: Project data to 2D
    Y = Xc @ V_top2

    # Ensure output has exactly 2 columns
    if Y.shape[1] != 2:
        print("Error: Output projection does not have exactly 2 dimensions.")
        sys.exit(1)

    # Step 7: Save output CSV (no headers)
    np.savetxt(output_file, Y, delimiter=',', fmt='%.6f')

if __name__ == "__main__":
    main()
