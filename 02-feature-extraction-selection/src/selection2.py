#supervised feature selection with the Fisher criterion.

#!/usr/bin/env python3
import sys
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 selection2.py datafile labelsfile outputfile")
        sys.exit(1)

    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]

    # Load data
    X = np.loadtxt(datafile, delimiter=',')
    y = np.loadtxt(labelsfile, delimiter=',')
    
    n_samples, n_features = X.shape
    classes = np.unique(y)

    fisher_scores = np.zeros(n_features)

    for j in range(n_features):
        global_mean_j = np.mean(X[:, j])
        b_j = 0.0
        w_j = 0.0

        for g in classes:
            class_indices = np.where(y == g)[0]
            X_g = X[class_indices, j]
            class_mean_j = np.mean(X_g)
            s_gj = np.sum((X_g - class_mean_j) ** 2)
            n_g = len(class_indices)

            b_j += n_g * (class_mean_j - global_mean_j) ** 2
            w_j += s_gj

        # Handle division by zero
        if w_j == 0:
            fisher_scores[j] = 1e10
        else:
            fisher_scores[j] = b_j / w_j

    # Select indices of two best features
    best_indices = np.argsort(fisher_scores)[-2:]  # largest two scores
    best_features = X[:, best_indices]

    # Save selected features
    np.savetxt(outputfile, best_features, delimiter=',', fmt='%.6f')

if __name__ == "__main__":
    main()
