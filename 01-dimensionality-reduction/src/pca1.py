import sys
import numpy as np
import csv
import os

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 pca_no_mean.py input_file output_file")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    # Check if input file exists
    if not os.path.isfile(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        sys.exit(1)

    try:
        # Load the CSV file into a numpy array
        X = np.loadtxt(input_file, delimiter=',')
    except Exception as e:
        print(f"Error reading input file: {e}")
        sys.exit(1)

    if X.ndim != 2 or X.shape[1] < 2:
        print("Error: Input data must be a 2D numeric array with at least 2 features.")
        sys.exit(1)

    # Compute R = X.T @ X
    R = X.T @ X

    # Compute eigenvalues and eigenvectors
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(R)
    except np.linalg.LinAlgError as e:
        print(f"Error computing eigenvalues: {e}")
        sys.exit(1)

    # Sort eigenvalues in descending order and get top 2 eigenvectors
    idx = np.argsort(eigenvalues)[::-1]  # descending order
    V_top2 = eigenvectors[:, idx[:2]]

    # Project the data
    Y = X @ V_top2

    # Save the result to output CSV
    try:
        np.savetxt(output_file, Y, delimiter=',', fmt='%.6f')
        print(f"2D projection saved to '{output_file}' successfully.")
    except Exception as e:
        print(f"Error writing output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
