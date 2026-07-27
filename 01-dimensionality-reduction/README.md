# 01 · Dimensionality Reduction

PCA (three variants) and classical MDS, each generated from the prompt in `prompts/` with the
matching filename. All implementations use only NumPy — no scikit-learn.

| Prompt | Script | What it does |
|---|---|---|
| `prompts/pca1.prompt` | `src/pca1.py` | PCA **without** mean subtraction (project onto top-2 eigenvectors of `X.T @ X`) |
| `prompts/pca2.prompt` | `src/pca2.py` | Standard PCA **with** mean subtraction |
| `prompts/pca3.prompt` | `src/pca3.py` | PCA on row-normalized (unit-length) data, then mean-centered |
| `prompts/mds.prompt`  | `src/mds.py`  | Classical (Torgerson) MDS with tunable distance exponent `alpha` |

`src/mds_alpha.py` and `src/outliers.py` are supporting scripts explored alongside the main
prompts (sweeping `alpha` values, outlier handling); `src/plot.py` and `notebooks/plot.ipynb`
visualize the 2D projections.

## Running

```bash
python src/pca1.py data/iris.txt outputs/pca1_iris_output.csv
python src/pca2.py data/iris.txt outputs/pca2_iris_output.csv
python src/pca3.py data/iris.txt outputs/pca3_iris_output.csv
python src/mds.py  data/iris.txt outputs/mds_iris_output.csv <alpha>
```

## Data

`data/iris.txt` and `data/wine.txt` are the standard UCI Iris/Wine feature matrices;
`data/Iris_with_x1/x2/x3.txt` are variants with extra synthetic dimensions used to stress-test
the PCA prompts, and `data/Outliers.txt` is a synthetic set for `outliers.py`.
