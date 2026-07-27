# 03 · Clustering & Graphs

The full spectral clustering pipeline, built up prompt by prompt: k-means++, a similarity
graph builder, a clustering-quality metric (Normalized Cut), and NJW spectral clustering that
calls back into the k-means++ implementation. All scripts use only NumPy.

| Prompt | Script | Role in the pipeline |
|---|---|---|
| `prompts/kmeanspp.prompt` | `src/kmeanspp.py` | k-means++ initialization + Lloyd's algorithm, multiple restarts, seed fixed at 34 |
| `prompts/qerror.prompt`   | `src/qerror.py`   | Standalone quantization error `E = Σ‖x_i − u_c(i)‖²` for any clustering |
| `prompts/graph.prompt`    | `src/graph.py`    | Full Gaussian similarity graph `W` from pairwise distances |
| `prompts/ncut.prompt`     | `src/ncut.py`     | Normalized Cut score for a given clustering + similarity graph |
| `prompts/spectral.prompt` | `src/spectral.py` | NJW spectral clustering: normalized Laplacian → top-k eigenvectors → k-means++ |

`src/fraction_xy.py` builds the reduced dataset (`iris_7_50.txt`) used to keep the graph-based
methods fast enough to run; `src/plot.py` visualizes the resulting clusters.

## Running the pipeline end to end

```bash
# 1. Take a random 50% sample of Iris (seed 7)
python src/fraction_xy.py data/iris.txt data/iris_labels.txt 0.5 7

# 2. Quantization error of an existing clustering
python src/qerror.py data/iris_7_50.txt data/iris_labels_7_50.txt

# 3. k-means++ clustering
python src/kmeanspp.py data/iris_7_50.txt 2 1 outputs/iris_kmeanspp.csv

# 4. Build the similarity graph
python src/graph.py data/iris_7_50.txt 0.3 outputs/iris_graph.csv

# 5. Normalized cut of a clustering against that graph
python src/ncut.py outputs/iris_graph.csv data/iris_labels_7_50.txt

# 6. Full spectral clustering
python src/spectral.py outputs/iris_graph.csv 4 outputs/iris_clusters.csv
```

`docs/kmeanspp_research.txt` and `docs/spectral_research.txt` are background notes referenced
while drafting the corresponding prompts.
