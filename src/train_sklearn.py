"""
Baseline model: predict treatment response (yes/no) from cell population counts,
using a RandomForest. This is the "get something working, boring and correct"
step before the PyTorch version.

Run: python src/train_sklearn.py
"""
from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

DATA_PATH = Path(__file__).parent.parent / "data" / "cell-count.csv"
MODEL_PATH = Path(__file__).parent.parent / "sklearn_model.joblib"

FEATURE_COLUMNS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    # only rows with a real response label (cancer patients on treatment)
    df = df[df["response"].isin(["yes", "no"])].copy()
    df["label"] = (df["response"] == "yes").astype(int)
    return df


def main():
    df = load_dataset()
    X = df[FEATURE_COLUMNS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, preds, target_names=["no", "yes"]))
    print(f"ROC AUC: {roc_auc_score(y_test, probs):.3f}")

    print("\nFeature importances:")
    for col, imp in sorted(zip(FEATURE_COLUMNS, clf.feature_importances_), key=lambda x: -x[1]):
        print(f"  {col:12s} {imp:.3f}")

    joblib.dump(clf, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
