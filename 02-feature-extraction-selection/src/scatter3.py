#minimize the within-class scatter

#!/usr/bin/env python3
import sys
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 scatter3.py datafile labelsfile outputfile")
        sys.exit(1)

    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]

    # Step 1: Load X and y
    X = np.loadtxt(datafile, delimiter=',')
    y = np.loadtxt(labelsfile, delimiter=',').astype(int)

    # Step 2: Group rows by label
    classes = {}
    for xi, yi in zip(X, y):
        if yi not in classes:
            classes[yi] = []
        classes[yi].append(xi)
    
    # Convert lists to numpy arrays
    for c in classes:
        classes[c] = np.vstack(classes[c])

    # Step 3: For each class compute scatter matrix
    scatter_matrices = []
    for c, Xc in classes.items():
        mean_c = np.mean(Xc, axis=0)
        diff = Xc - mean_c
        S = diff.T @ diff
        scatter_matrices.append(S)

    # Step 4: Within-class scatter matrix
    W = np.zeros_like(scatter_matrices[0])
    for S in scatter_matrices:
        W += S

    # Step 5: Eigen-decomposition
    eigenvals, eigenvecs = np.linalg.eigh(W)

    # Step 6: Select eigenvectors with smallest eigenvalues
    idx = np.argsort(eigenvals)[:2]  # two smallest
    Wproj = eigenvecs[:, idx]        # m-by-2 projection matrix

    # Step 7: Compute projected data
    Z = X @ Wproj

    # Step 8: Save CSV (no header, no text)
    np.savetxt(outputfile, Z, delimiter=',')

if __name__ == "__main__":
    main()
