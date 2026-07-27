# ML Prompt Engineering Portfolio

A collection of three machine learning mini-projects (dimensionality reduction, feature
extraction/selection, and graph-based clustering) where **every algorithm was implemented by
prompting an LLM**, rather than hand-writing the code from scratch.

The interesting artifact in this repo isn't just the Python — it's the `.prompt` file sitting
next to every `.py` file. Each `.prompt` is the exact specification that was handed to the model
to generate the corresponding implementation. Read them side by side and you can see how the
precision of the prompt determined the correctness of the output.

```
prompt-engineered-ml-algorithms/
|── 01-dimensionality-reduction/    PCA (3 variants) + classical MDS
|── 02-feature-extraction-selection/ Scatter-matrix projections + filter-based feature selection
|── 03-clustering-graphs/           k-means++, similarity graphs, normalized cut, spectral clustering
```

Each subfolder is self-contained:

| Folder      | Contents |
|-------------|----------|
| `prompts/`  | The `.prompt` files — the actual instructions sent to the model |
| `src/`      | The `.py` files the model generated from those prompts |
| `data/`     | Input datasets (Iris, Wine, synthetic variants) |
| `outputs/`  | Generated CSVs / plots from running the code |
| `docs/`     | Assignment PDFs / research notes referenced while writing prompts |

See [`PROMPT_ENGINEERING.md`](PROMPT_ENGINEERING.md) for a breakdown of the prompting patterns
used across all 20+ prompts and why they work.

## Projects at a glance

### 01 · Dimensionality Reduction
Four prompts, each specifying a distinct linear-algebra recipe: PCA without mean-centering,
PCA with mean-centering, PCA with row-normalization, and classical (Torgerson) MDS with a
tunable distance exponent `alpha`.

### 02 · Feature Extraction & Selection
Eleven prompts covering supervised and unsupervised projections: mixture scatter, within-class
scatter, between-class scatter, Fisher-style ratio scatter (generalized eigenproblem), a
regularized discriminant variant, and three filter/wrapper feature-selection methods
(Pearson correlation, Fisher score, least-squares RFE).

### 03 · Clustering & Graphs
Five prompts implementing the spectral clustering pipeline end to end: k-means++ with
Lloyd's algorithm, quantization error, full Gaussian similarity graphs, Normalized Cut (NCut)
scoring, and NJW spectral clustering built on top of the earlier k-means++ prompt.

## Running the code

Every script is self-contained and takes its inputs as command-line arguments, e.g.:

```bash
cd 01-dimensionality-reduction
python src/pca1.py data/iris.txt outputs/pca1_iris_output.csv
```

See the `README.md` inside each subfolder for the exact commands for every script.

## Requirements

All generated code intentionally uses **only NumPy and the Python standard library** — this
constraint was baked into nearly every prompt so the resulting implementations are transparent
and dependency-free (no scikit-learn, pandas, or scipy).

```bash
pip install numpy matplotlib
```
