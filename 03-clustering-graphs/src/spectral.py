import numpy as np
import sys

# -------------------------------
# K-means++ implementation
# -------------------------------
def kmeans_pp(X, k, seed=34, max_iters=300):
    np.random.seed(seed)
    n = X.shape[0]

    # Step 1: choose first center uniformly at random
    centers = []
    idx = np.random.randint(n)
    centers.append(X[idx])

    # Step 2: choose remaining centers
    for _ in range(1, k):
        dists = np.array([min(np.sum((x - c)**2) for c in centers) for x in X])
        probs = dists / np.sum(dists)
        chosen_idx = np.random.choice(n, p=probs)
        centers.append(X[chosen_idx])
    
    centers = np.array(centers)

    # Step 3: Run Lloyd's algorithm
    labels = np.zeros(n, dtype=int)
    for iteration in range(max_iters):
        # Assign labels
        for i in range(n):
            labels[i] = np.argmin(np.sum((X[i] - centers)**2, axis=1))
        # Update centers
        new_centers = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centers[j] for j in range(k)])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers

    return labels

# -------------------------------
# Spectral Clustering (NJW)
# -------------------------------
def spectral_clustering(W, k):
    n = W.shape[0]
    # Degree matrix
    D = np.diag(np.sum(W, axis=1))
    # Normalized Laplacian L = D^(-1/2) (D - W) D^(-1/2)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D)))
    L = D_inv_sqrt @ (D - W) @ D_inv_sqrt

    # Eigen decomposition
    eigvals, eigvecs = np.linalg.eigh(L)
    # Select k smallest eigenvectors
    U = eigvecs[:, :k]

    # Normalize each row of U to unit length
    U_norm = U / np.linalg.norm(U, axis=1, keepdims=True)

    # Run k-means++ on rows of U_norm
    labels = kmeans_pp(U_norm, k)
    return labels

# -------------------------------
# Main function
# -------------------------------
def main():
    if len(sys.argv) != 4:
        print("Usage: python3 spectral.py W.csv k output.txt")
        sys.exit(1)

    W_file = sys.argv[1]
    k = int(sys.argv[2])
    output_file = sys.argv[3]

    # Load similarity matrix
    W = np.loadtxt(W_file, delimiter=',')

    # Spectral clustering
    labels = spectral_clustering(W, k)

    # Save output labels
    np.savetxt(output_file, labels, fmt='%d', delimiter=',')

if __name__ == "__main__":
    main()
