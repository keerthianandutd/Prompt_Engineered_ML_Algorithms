#!/usr/bin/env python3

import sys
import numpy as np

def load_data(data_file, labels_file):
    """Load the data matrix X and label vector y from CSV files."""
    X = np.loadtxt(data_file, delimiter=',')
    y = np.loadtxt(labels_file, delimiter=',')
    return X, y

def linear_discriminant_weights(X, y):
    """Compute linear discriminant weights using least squares.

    Formula: a = (X^T X)^(-1) X^T y
    Adds a bias term internally, but discards it for feature weights.
    """
    n_samples = X.shape[0]
    
    # Add bias column of ones
    X_bias = np.hstack((np.ones((n_samples, 1)), X))
    
    # Least squares solution
    # a = (X^T X)^(-1) X^T y
    XtX = X_bias.T @ X_bias
    Xty = X_bias.T @ y
    a = np.linalg.inv(XtX) @ Xty
    
    # Discard bias (first element)
    weights = a[1:]
    return weights

def rfe(X, y, final_features=2):
    """Recursive Feature Elimination (RFE) to reduce features."""
    X_current = X.copy()
    feature_indices = list(range(X.shape[1]))

    while X_current.shape[1] > final_features:
        # Compute weights
        weights = linear_discriminant_weights(X_current, y)
        
        # Identify feature with smallest absolute weight
        min_idx = np.argmin(np.abs(weights))
        
        # Remove that feature
        X_current = np.delete(X_current, min_idx, axis=1)
        del feature_indices[min_idx]
    
    return X_current

def save_output(X_reduced, output_file):
    """Save reduced feature matrix to CSV."""
    np.savetxt(output_file, X_reduced, delimiter=',')

def main():
    if len(sys.argv) != 4:
        print("Usage: python3 selection3.py data_file labels_file output_file")
        sys.exit(1)
    
    data_file = sys.argv[1]
    labels_file = sys.argv[2]
    output_file = sys.argv[3]
    
    # Load data
    X, y = load_data(data_file, labels_file)
    
    # Recursive Feature Elimination
    X_reduced = rfe(X, y)
    
    # Save output
    save_output(X_reduced, output_file)
    print(f"Reduced matrix saved to {output_file} with shape {X_reduced.shape}")

if __name__ == "__main__":
    main()
