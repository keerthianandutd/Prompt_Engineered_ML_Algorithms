# 02 · Feature Extraction & Selection

Eight scatter-matrix-based projection methods plus three feature-selection methods, each
generated from its matching prompt in `prompts/`. All use only NumPy.

## Scatter-matrix projections (`scatter1`–`scatter8`)

| Script | Criterion | Eigenvectors kept |
|---|---|---|
| `scatter1.py` | Mixture (total) scatter | 2 **smallest** eigenvalues |
| `scatter2.py` | Mixture (total) scatter | 2 **largest** eigenvalues |
| `scatter3.py` | Within-class scatter | 2 **smallest** eigenvalues |
| `scatter4.py` | Within-class scatter | 2 **largest** eigenvalues |
| `scatter5.py` | Between-class scatter | 2 **smallest** eigenvalues (minimizes class separation) |
| `scatter6.py` | Between-class scatter | 2 **largest** eigenvalues (maximizes class separation) |
| `scatter7.py` | Generalized eigenproblem for **B, W** (Fisher-style ratio) | 2 smallest real eigenvalues |
| `scatter8.py` | Regularized `inv(W + εI) @ B` | 2 **largest** eigenvalues |

## Feature selection (`selection1`–`selection3`)

| Script | Method |
|---|---|
| `selection1.py` | Top-2 features by absolute Pearson correlation with the label |
| `selection2.py` | Top-2 features by Fisher score (between-class / within-class variance ratio) |
| `selection3.py` | Recursive Feature Elimination using least-squares discriminant weights |

## Running

```bash
python src/scatter1.py data/wine.txt data/wine_labels.txt outputs/scatter1_wine_output.csv
python src/plot.py outputs/scatter1_wine_output.csv data/wine_labels.txt   # visualize

python src/selection1.py data/wine.txt data/wine_labels.txt outputs/selection1_wine_output.csv
```

The same pattern (`<script> data/wine.txt data/wine_labels.txt outputs/<script>_wine_output.csv`)
applies to every `scatter*` and `selection*` script; swap in `data/iris.txt` /
`data/iris_labels.txt` to run against Iris instead. `docs/Project-2.pdf` is the original
assignment brief the prompts were written against.
