import numpy as np
import subprocess
import os

# ===============================================
# 1️⃣ Configuration
# ===============================================
datasets = ["Iris.txt"]        # you can add "Wine.txt" here if you like
alphas = [0.1, 0.2, 0.5, 1.0, 2.0]
mds_script = "mds.py"

# helper to run a shell command safely
def run_command(cmd):
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

# compute eigenvalue energy ratio for the 2D embedding
def compute_energy_ratio(input_file, alpha):
    # read input data and recompute Gram matrix to get eigenvalues
    X = np.loadtxt(input_file, delimiter=",")
    n = X.shape[0]
    # pairwise distances
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    D = D ** alpha
    D2 = D ** 2

    # double-centering
    row_mean = D2.mean(axis=1, keepdims=True)
    col_mean = D2.mean(axis=0, keepdims=True)
    grand_mean = D2.mean()
    G = -0.5 * (D2 - row_mean - col_mean + grand_mean)

    # eigen decomposition
    eigvals, _ = np.linalg.eigh(G)
    eigvals = np.sort(eigvals)[::-1]  # descending order
    eigvals[eigvals < 0] = 0
    total = eigvals.sum()
    energy = (eigvals[0] + eigvals[1]) / total if total > 0 else 0
    return round(float(energy * 100), 2)

# ===============================================
# 2️⃣ Run MDS for each dataset and alpha
# ===============================================
results = []

for dataset in datasets:
    for alpha in alphas:
        output_file = f"{os.path.splitext(dataset)[0]}_mds_a{alpha}_2d.csv"
        run_command(["python", mds_script, dataset, output_file, str(alpha)])
        energy_ratio = compute_energy_ratio(dataset, alpha)
        results.append((dataset, alpha, output_file, energy_ratio))
        print(f"{dataset} α={alpha} → Energy(Top2) = {energy_ratio}%")

# ===============================================
# 3️⃣ Print summary
# ===============================================
print("\n================ MDS α EXPERIMENT RESULTS ================")
print(" Dataset     | Alpha | 2D Energy (%) ")
print("-------------|--------|---------------")
for r in results:
    print(f" {r[0]:<11} | {r[1]:<5} | {r[3]:>11}%")
print("==========================================================")
