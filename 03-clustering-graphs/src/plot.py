import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def main():
    # Expect 2 or 3 arguments: file_2dpoints [file_labels]
    if len(sys.argv) not in (2, 3):
        print("usage: python3 plot.py file_2dpoints [file_labels]")
        sys.exit(1)

    # Load the 2D points
    try:
        X = np.genfromtxt(sys.argv[1], delimiter=',', autostrip=True)
    except Exception as e:
        print("Error while reading the 2D points file:", e)
        sys.exit(1)

    # Reshape if a single row
    if X.ndim == 1:
        if X.shape[0] < 2:
            print("Error: The data file must contain at least 2 columns.")
            sys.exit(1)
        X = X.reshape(1, -1)

    if X.shape[1] < 2:
        print("Error: The data must have at least two columns.")
        sys.exit(1)

    x1 = X[:, 0]
    x2 = X[:, 1]

    labels = None
    if len(sys.argv) == 3:
        try:
            labels = np.genfromtxt(sys.argv[2], dtype=int)
        except Exception as e:
            print("Error while reading labels file:", e)
            sys.exit(1)

        if labels.shape[0] != X.shape[0]:
            print("Error: Number of labels does not match number of data points.")
            sys.exit(1)

    fig, ax = plt.subplots()

    # If no labels, simple scatter
    if labels is None:
        ax.scatter(x1, x2, s=20)
    else:
        # Color-coding by label
        unique_labels = np.unique(labels)

        # Tab10 colormap
        cmap = plt.colormaps["tab10"]

        # Create a list of colors (one per label)
        colors = [cmap(i % cmap.N) for i in range(len(unique_labels))]

        for idx, label in enumerate(unique_labels):
            mask = (labels == label)
            ax.scatter(x1[mask], x2[mask], s=20, color=colors[idx], label=f"Label {label}")

        ax.legend(title="Labels")

    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title("2D Projection Plot")

    # Save figure to PDF
    pdf_name = sys.argv[1] + "_plot.pdf"
    with PdfPages(pdf_name) as pdf:
        pdf.savefig(fig)

    print("Plot saved as:", pdf_name)


if __name__ == "__main__":
    main()
