import numpy as np
import subprocess
import os
import sys

# ------------------------------
# 1. Setup: filenames and outliers
# ------------------------------
base_file = "Iris.txt"

outlier_vectors = {
    "x1": [50.0, 50.0, 50.0, 50.0],
    "x2": [10.0, 0.0, 0.0, 0.0],
    "x3": [0.0, 0.0, 0.0, 10.0]
}

pca_versions = ["pca1.py", "pca2.py", "pca3.py"]

# helper to run a shell command and print neatly
def run_command(cmd):
    print(f"Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

# ------------------------------
# 2. Create new datasets with outliers
# ------------------------------
for key, vec in outlier_vectors.items():
    out_file = f"Iris_with_{key}.txt"
    with open(base_file, "r") as f_in, open(out_file, "w") as f_out:
        lines = f_in.read().strip()
        f_out.write(lines + "\n" + ",".join(map(str, vec)) + "\n")
    print(f"Created {out_file} with outlier {key}: {vec}")

# ------------------------------
# 3. Function to compute mean displacement
# ------------------------------
def mean_displacement(file1, file2):
    try:
        Y1 = np.loadtxt(file1, delimiter=",")
        Y2 = np.loadtxt(file2, delimiter=",")
        # handle sign flips of eigenvectors
        for dim in range(min(Y1.shape[1], 2)):
            if np.corrcoef(Y1[:, dim], Y2[:Y1.shape[0], dim])[0, 1] < 0:
                Y2[:, dim] *= -1
        disp = np.mean(np.linalg.norm(Y1 - Y2[:Y1.shape[0], :], axis=1))
        return round(float(disp), 4)
    except Exception as e:
        return f"Error: {e}"

# ------------------------------
# 4. Run PCA programs and measure displacements
# ------------------------------
results = []

for pca in pca_versions:
    base_out = f"{pca[:-3]}_base.csv"
    # run original PCA
    run_command(["python", pca, base_file, base_out])
    print(f"Created baseline: {base_out}")

    for key in outlier_vectors:
        input_file = f"Iris_with_{key}.txt"
        output_file = f"{pca[:-3]}_{key}.csv"
        run_command(["python", pca, input_file, output_file])
        disp = mean_displacement(base_out, output_file)
        results.append((pca[:-3], key, disp))
        print(f"{pca[:-3]} with {key} → mean displacement = {disp}")

print("\n================ OUTLIER RESULTS ================")
print(" PCA Version | Outlier | Mean Displacement ")
print("-------------|----------|-------------------")
for r in results:
    print(f" {r[0]:<11} | {r[1]:<7} | {r[2]}")
print("=================================================")
