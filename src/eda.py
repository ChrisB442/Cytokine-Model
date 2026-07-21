"""
Quick exploratory data analysis on cell-count.csv.

Run: python src/eda.py

This is deliberately simple pandas practice: groupby, describe, a couple of
plots saved to disk (no notebook needed).
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # write to file instead of needing a display
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).parent.parent / "data" / "cell-count.csv"
OUT_DIR = Path(__file__).parent.parent / "eda_output"
CELL_COLUMNS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]


def main():
    OUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("--- shape ---")
    print(df.shape)

    print("\n--- subjects per condition ---")
    print(df.drop_duplicates("subject")["condition"].value_counts())

    print("\n--- cell counts by response ---")
    responders = df[df["response"].isin(["yes", "no"])]
    print(responders.groupby("response")[CELL_COLUMNS].mean())

    # boxplot of each cell type by response
    fig, axes = plt.subplots(1, len(CELL_COLUMNS), figsize=(20, 4))
    for ax, col in zip(axes, CELL_COLUMNS):
        responders.boxplot(column=col, by="response", ax=ax)
        ax.set_title(col)
    plt.suptitle("Cell counts by treatment response")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "cell_counts_by_response.png")
    print(f"\nSaved plot to {OUT_DIR / 'cell_counts_by_response.png'}")


if __name__ == "__main__":
    main()
