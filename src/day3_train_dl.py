import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_DIR / "outputs" / "day3_dl_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_fast_colab import load_split

CLASS_NAMES = [
    "0_Dusuk_Risk_Kuru_Temiz",
    "1_Orta_Risk_Islak_Erimis",
    "2_Yuksek_Risk_Kar_Kapli",
    "3_Kritik_Risk_Buz_Sulu_Kar",
]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class FallbackSurfaceCNN(nn.Module):
    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(num_classes: int = 4) -> nn.Module:
    try:
        from torchvision.models import ResNet18_Weights, resnet18

        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    except Exception:
        return FallbackSurfaceCNN(num_classes=num_classes)


def to_tensor_dataset(X_rgb: np.ndarray, y: np.ndarray, augment: bool = False, seed: int = 42) -> TensorDataset:
    x_chw = np.transpose(X_rgb.astype(np.float32) / 255.0, (0, 3, 1, 2))
    if augment:
        rng = np.random.default_rng(seed)
        for i in range(len(x_chw)):
            if rng.random() < 0.5:
                x_chw[i] = x_chw[i, :, :, ::-1]
            k = int(rng.integers(0, 4))
            if k > 0:
                x_chw[i] = np.rot90(x_chw[i], k=k, axes=(1, 2))
    x_norm = (x_chw - IMAGENET_MEAN) / IMAGENET_STD
    return TensorDataset(torch.from_numpy(np.ascontiguousarray(x_norm)), torch.from_numpy(y.astype(np.int64)))


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())
    return np.concatenate(all_targets), np.concatenate(all_preds)


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 3 DL baseline training for winter road & sidewalk risk")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")

    train_ds = to_tensor_dataset(X_train, y_train, augment=True, seed=args.seed)
    val_ds = to_tensor_dataset(X_val, y_val, augment=False)
    test_ds = to_tensor_dataset(X_test, y_test, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_f1 = -1.0
    best_epoch = -1
    ckpt_path = OUT_DIR / "best_model.pt"
    history = []

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)

        train_loss = running_loss / max(1, len(train_ds))
        val_y, val_preds = predict_loader(model, val_loader, device)
        val_acc = float(accuracy_score(val_y, val_preds))
        val_macro_f1 = float(f1_score(val_y, val_preds, average="macro", zero_division=0))

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_macro_f1,
        })

        if val_macro_f1 >= best_val_f1:
            best_val_f1 = val_macro_f1
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_macro_f1:.4f}"
        )

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test_y, test_preds = predict_loader(model, test_loader, device)
    elapsed_sec = round(time.time() - t0, 2)

    test_acc = float(accuracy_score(test_y, test_preds))
    test_macro_f1 = float(f1_score(test_y, test_preds, average="macro", zero_division=0))
    test_weighted_f1 = float(f1_score(test_y, test_preds, average="weighted", zero_division=0))
    cm = confusion_matrix(test_y, test_preds, labels=[0, 1, 2, 3])
    report_dict = classification_report(
        test_y,
        test_preds,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model": model.__class__.__name__,
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "test_accuracy": test_acc,
        "test_macro_f1": test_macro_f1,
        "test_weighted_f1": test_weighted_f1,
        "elapsed_sec": elapsed_sec,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "history": history,
    }

    (OUT_DIR / "day3_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0:Clear", "1:Wet", "2:Snow", "3:Ice"])
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(f"Day 3 {model.__class__.__name__} Test (Macro-F1={test_macro_f1:.3f})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"\nBest Epoch: {best_epoch} (Val Macro-F1: {best_val_f1:.4f}) | Time: {elapsed_sec}s")
    print(f"Test Accuracy: {test_acc:.4f} | Macro-F1: {test_macro_f1:.4f} | Weighted-F1: {test_weighted_f1:.4f}")
    print("Saved DL artifacts to:", OUT_DIR)


if __name__ == "__main__":
    main()
