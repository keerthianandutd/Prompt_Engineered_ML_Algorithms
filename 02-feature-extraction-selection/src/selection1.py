#supervised feature selection with the Pearson correlation criterion.

#!/usr/bin/env python3
import sys
import numpy as np

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 selection1.py datafile labelsfile outputfile")
        sys.exit(1)

    datafile = sys.argv[1]
    labelsfile = sys.argv[2]
    outputfile = sys.argv[3]

    # 1. Load data
    X = np.loadtxt(datafile, delimiter=',')
    y = np.loadtxt(labelsfile, delimiter=',')
    
    n_features = X.shape[1]
    scores = np.zeros(n_features)

    # 2. Compute Pearson correlation for each feature
    mean_y = np.mean(y)
    sy = np.sum((y - mean_y)**2)
    
    for j in range(n_features):
        x_j = X[:, j]
        mean_j = np.mean(x_j)
        sj = np.sum((x_j - mean_j)**2)
        cjy = np.sum((x_j - mean_j) * (y - mean_y))
        r_j = cjy / np.sqrt(sj * sy) if sj != 0 and sy != 0 else 0
        scores[j] = abs(r_j)
    
    # 3. Select top TWO features
    top_two_indices = np.argsort(scores)[-2:]  # last two indices are largest
    
    # 4. Extract columns and save
    selected_features = X[:, top_two_indices]
    np.savetxt(outputfile, selected_features, delimiter=',', fmt='%.6f')

if __name__ == "__main__":
    main()
