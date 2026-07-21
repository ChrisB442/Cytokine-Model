"""
Same response-prediction problem as train_sklearn.py, but as a small PyTorch
MLP. The point of this script isn't accuracy (a random forest will likely win
on 5 tabular features) — it's reps with the PyTorch training loop, tensors,
and device handling (`cuda` if available, else `cpu`), which is the part that
transfers directly to real deep-learning work later (e.g. imaging).

Run: python src/train_torch.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

DATA_PATH = Path(__file__).parent.parent / "data" / "cell-count.csv"
MODEL_PATH = Path(__file__).parent.parent / "torch_model.pt"

FEATURE_COLUMNS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ResponseMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    df = df[df["response"].isin(["yes", "no"])].copy()
    df["label"] = (df["response"] == "yes").astype(int)
    return df


def main():
    print(f"Using device: {DEVICE}")

    df = load_dataset()
    X = df[FEATURE_COLUMNS].values.astype(np.float32)
    y = df["label"].values.astype(np.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    model = ResponseMLP(n_features=len(FEATURE_COLUMNS)).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    n_epochs = 30
    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train loss {total_loss / len(train_ds):.4f}")

    model.eval()
    with torch.no_grad():
        X_test_t = torch.from_numpy(X_test).to(DEVICE)
        logits = model(X_test_t)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(int)

    print()
    print(classification_report(y_test, preds, target_names=["no", "yes"]))
    print(f"ROC AUC: {roc_auc_score(y_test, probs):.3f}")

    torch.save(
        {"model_state": model.state_dict(), "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_},
        MODEL_PATH,
    )
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
