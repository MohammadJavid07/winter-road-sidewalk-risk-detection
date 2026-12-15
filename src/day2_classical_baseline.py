import json
from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_DIR / "outputs" / "day2_classical_baseline"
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


def compute_glcm_features(gray: np.ndarray, levels: int = 32) -> np.ndarray:
    """Computes normalized GLCM contrast, homogeneity, energy, and correlation across 4 angles."""
    quantized = np.clip((gray.astype(np.float32) / 256.0) * levels, 0, levels - 1).astype(np.uint8)
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]  # 0, 45, 90, 135 deg
    idx_i = np.arange(levels, dtype=np.float32)[:, None]
    idx_j = np.arange(levels, dtype=np.float32)[None, :]
    diff_sq = (idx_i - idx_j) ** 2
    denom_hom = 1.0 + np.abs(idx_i - idx_j)

    feats = []
    for dy, dx in offsets:
        y0_src = max(0, -dy)
        y1_src = quantized.shape[0] - max(0, dy)
        x0_src = max(0, -dx)
        x1_src = quantized.shape[1] - max(0, dx)

        y0_dst = y0_src + dy
        y1_dst = y1_src + dy
        x0_dst = x0_src + dx
        x1_dst = x1_src + dx

        a = quantized[y0_src:y1_src, x0_src:x1_src].ravel()
        b = quantized[y0_dst:y1_dst, x0_dst:x1_dst].ravel()

        mat = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(mat, (a, b), 1.0)
        mat = mat + mat.T  # symmetric GLCM
        total = mat.sum()
        if total > 0:
            mat /= total

        contrast = float(np.sum(mat * diff_sq))
        homogeneity = float(np.sum(mat / denom_hom))
        energy = float(np.sum(mat ** 2))

        p_i = mat.sum(axis=1, keepdims=True)
        p_j = mat.sum(axis=0, keepdims=True)
        mu_i = float(np.sum(idx_i * p_i))
        mu_j = float(np.sum(idx_j * p_j))
        std_i = float(np.sqrt(np.sum(((idx_i - mu_i) ** 2) * p_i))) + 1e-8
        std_j = float(np.sqrt(np.sum(((idx_j - mu_j) ** 2) * p_j))) + 1e-8
        correlation = float(np.sum(((idx_i - mu_i) * (idx_j - mu_j)) * mat) / (std_i * std_j))

        feats.extend([contrast, homogeneity, energy, correlation])

    return np.asarray(feats, dtype=np.float32)


def extract_feature_vector(rgb_img: np.ndarray) -> np.ndarray:
    """Extracts GLCM texture + HSV/CIELAB color & illumination features from a single RGB image."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB).astype(np.float32)

    glcm_vec = compute_glcm_features(gray)

    # HSV channel moments: Hue, Saturation, Value
    hsv_mean = hsv.mean(axis=(0, 1))
    hsv_std = hsv.std(axis=(0, 1))

    # CIELAB channel moments: L* (luminance), a* (green-red), b* (blue-yellow)
    lab_mean = lab.mean(axis=(0, 1))
    lab_std = lab.std(axis=(0, 1))

    # Highlight / glare and low-luminance ratios (useful for ice/wet vs dry/snow)
    v_norm = hsv[:, :, 2] / 255.0
    s_norm = hsv[:, :, 1] / 255.0
    glare_ratio = float(np.mean((v_norm > 0.85) & (s_norm < 0.20)))
    dark_ratio = float(np.mean(v_norm < 0.25))

    return np.concatenate([
        glcm_vec,
        hsv_mean,
        hsv_std,
        lab_mean,
        lab_std,
        np.array([glare_ratio, dark_ratio], dtype=np.float32),
    ])


def extract_features(X_rgb: np.ndarray) -> np.ndarray:
    return np.stack([extract_feature_vector(img) for img in X_rgb], axis=0)


def main() -> None:
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")

    F_train = extract_features(X_train)
    F_val = extract_features(X_val)
    F_test = extract_features(X_test)

    best_c = 1.0
    best_val_f1 = -1.0
    for c_val in [0.1, 1.0, 10.0, 50.0]:
        clf = make_pipeline(
            StandardScaler(),
            SVC(C=c_val, kernel="rbf", gamma="scale", class_weight="balanced", random_state=42),
        )
        clf.fit(F_train, y_train)
        val_preds = clf.predict(F_val)
        val_macro_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_c = c_val

    # Refit on train + val with best C, then evaluate once on held-out test set
    X_tr_val = np.vstack([F_train, F_val])
    y_tr_val = np.concatenate([y_train, y_val])

    final_model = make_pipeline(
        StandardScaler(),
        SVC(C=best_c, kernel="rbf", gamma="scale", class_weight="balanced", random_state=42),
    )
    final_model.fit(X_tr_val, y_tr_val)
    test_preds = final_model.predict(F_test)

    test_acc = float(accuracy_score(y_test, test_preds))
    test_macro_f1 = float(f1_score(y_test, test_preds, average="macro", zero_division=0))
    test_weighted_f1 = float(f1_score(y_test, test_preds, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, test_preds, labels=[0, 1, 2, 3])
    report_dict = classification_report(
        y_test,
        test_preds,
        labels=[0, 1, 2, 3],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model": "GLCM + HSV/CIELAB + RBF-SVM",
        "feature_dim": int(F_train.shape[1]),
        "best_C_val_macro_f1": best_c,
        "val_macro_f1": float(best_val_f1),
        "test_accuracy": test_acc,
        "test_macro_f1": test_macro_f1,
        "test_weighted_f1": test_weighted_f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }

    (OUT_DIR / "day2_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0:Clear", "1:Wet", "2:Snow", "3:Ice"])
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(f"Day 2 GLCM+HSV/LAB+SVM Test (Macro-F1={test_macro_f1:.3f})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Feature dim: {F_train.shape[1]} | Best C: {best_c} (Val Macro-F1: {best_val_f1:.4f})")
    print(f"Test Accuracy: {test_acc:.4f} | Macro-F1: {test_macro_f1:.4f} | Weighted-F1: {test_weighted_f1:.4f}")
    print("\nClassification Report (Test):")
    print(
        classification_report(
            y_test,
            test_preds,
            labels=[0, 1, 2, 3],
            target_names=CLASS_NAMES,
            digits=4,
            zero_division=0,
        )
    )
    print("Saved metrics & confusion matrix to:", OUT_DIR)


if __name__ == "__main__":
    main()