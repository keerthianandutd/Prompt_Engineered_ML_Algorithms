import sys
import numpy as np

def main():
    # Check for correct number of arguments
    if len(sys.argv) != 4:
        print("Usage: python3 mds.py <input_file> <output_file> <alpha>")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]

    try:
        alpha = float(sys.argv[3])
    except ValueError:
        print("Error: alpha must be a numeric value.")
        sys.exit(1)

    # Read input CSV file
    try:
        X = np.loadtxt(input_file, delimiter=',')
    except Exception as e:
        print(f"Error reading input file: {e}")
        sys.exit(1)

    # Compute pairwise Euclidean distance matrix D
    sum_X = np.sum(X ** 2, axis=1)
    D = np.sqrt(np.maximum(sum_X[:, None] + sum_X[None, :] - 2 * np.dot(X, X.T), 0.0))

    # Raise distances to the power alpha
    D = D ** alpha

    # Compute squared distances
    D2 = D ** 2

    # Compute centered Gram matrix using double centering
    row_mean = np.mean(D2, axis=1, keepdims=True)
    col_mean = np.mean(D2, axis=0, keepdims=True)
    grand_mean = np.mean(D2)
    G = -0.5 * (D2 - row_mean - col_mean + grand_mean)

    # Eigen decomposition
    eigvals, eigvecs = np.linalg.eigh(G)

    # Sort eigenvalues and corresponding eigenvectors in descending order
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:, idx]

    # Keep top 2 positive eigenvalues
    eigvals = np.maximum(eigvals, 0)
    top2 = eigvals[:2]
    V = eigvecs[:, :2]

    # Compute coordinates: Y = V * sqrt(eigvals)
    Y = V * np.sqrt(top2)

    # Save output as CSV (no headers)
    try:
        np.savetxt(output_file, Y, delimiter=',')
    except Exception as e:
        print(f"Error writing output file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
