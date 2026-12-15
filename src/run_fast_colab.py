from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch

REPO_DIR = Path("/content/winter-road-sidewalk-risk-detection")
MANIFEST_PATH = REPO_DIR / "outputs" / "day1_metadata" / "fast_manifest.csv"


def load_split(split_name: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(MANIFEST_PATH)
    sub = df[df["split"] == split_name].reset_index(drop=True)
    images = []
    for rel_path in sub["image_path"]:
        img = cv2.imread(str(REPO_DIR / rel_path))
        if img is None:
            raise FileNotFoundError(f"Missing cached image: {REPO_DIR / rel_path}")
        images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    X = np.stack(images, axis=0)
    y = sub["label"].to_numpy(dtype=np.int64)
    return X, y


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} | No Drive mount required")

    for split in ["train", "val", "test"]:
        X_s, y_s = load_split(split)
        counts = np.bincount(y_s, minlength=4).tolist()
        print(f"{split:5s}: X={X_s.shape}, y={y_s.shape}, class_counts={counts}")