import gc
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
import torch

# ==============================================================================
# 1. ENVIRONMENT & PATH CONFIGURATION (COLAB T4 + GOOGLE DRIVE)
# ==============================================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    print(f"GPU Detected: {torch.cuda.get_device_name(0)} | VRAM (GB): {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}")
else:
    print("WARNING: No GPU detected. Switch Colab Runtime to T4 GPU.")

DRIVE_ROOT = Path("/content/drive/MyDrive/winter_risk_project")
RAW_DATA_DIR = DRIVE_ROOT / "data/raw_mapped"          # Place mapped folders 0..3 or source folders here
PREP_DATA_DIR = DRIVE_ROOT / "preprocessed"            # Stores raw_roi and clahe_roi images + manifests
META_DIR = Path("outputs/day1_metadata")               # Committed to GitHub for paper reproducibility

for p in [RAW_DATA_DIR, PREP_DATA_DIR / "raw_roi", PREP_DATA_DIR / "clahe_roi", META_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Map common folder/label names into our 4-class winter risk taxonomy
LABEL_TO_RISK = {
    # Class 0: Düşük Risk (Clear / Dry)
    "clear": 0,
    "clear_surface": 0,
    "dry": 0,
    "dry_road": 0,
    "normal": 0,
    "0": 0,
    # Class 1: Orta Risk (Wet / Melted / Plowed traces)
    "wet": 1,
    "wet_road": 1,
    "melted": 1,
    "melted_snow": 1,
    "plowed": 1,
    "plowed_surface": 1,
    "1": 1,
    # Class 2: Yüksek Risk (Snow-Covered)
    "snow": 2,
    "fresh_snow": 2,
    "heavy_snow": 2,
    "light_covered": 2,
    "medium_to_heavy_covered": 2,
    "snowy": 2,
    "2": 2,
    # Class 3: Kritik Risk (Ice / Slush / Slippery)
    "ice": 3,
    "icy": 3,
    "black_ice": 3,
    "slush": 3,
    "slushy": 3,
    "3": 3,
}

RISK_NAMES_TR = {
    0: "0_Dusuk_Risk_Kuru_Temiz",
    1: "1_Orta_Risk_Islak_Erimis",
    2: "2_Yuksek_Risk_Kar_Kapli",
    3: "3_Kritik_Risk_Buz_SuluKar",
}

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def infer_scene_group(file_path: Path, img_bytes: bytes) -> str:
    """
    Infers a sequence/scene group ID from filename prefixes (e.g., cam01_001.jpg -> cam01_001)
    or falls back to a content hash prefix so grouped splitting prevents near-duplicate leakage.
    """
    stem_parts = file_path.stem.replace("-", "_").split("_")
    if len(stem_parts) >= 2 and stem_parts[-1].isdigit():
        prefix = "_".join(stem_parts[:-1])
        return f"{file_path.parent.name}__{prefix}"
    return f"{file_path.parent.name}__{hashlib.md5(img_bytes).hexdigest()[:10]}"


def extract_roi(img_bgr: np.ndarray, top_crop_ratio: float = 0.25) -> np.ndarray:
    """
    Focuses on lower road/sidewalk region by cropping top sky/upper frame and
    resizing to a standard 256x256 input for T4 training/ablation.
    """
    h, w, _ = img_bgr.shape
    y_start = int(h * top_crop_ratio)
    roi = img_bgr[y_start:h, 0:w]
    return cv2.resize(roi, (256, 256), interpolation=cv2.INTER_AREA)


def apply_cielab_clahe(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: tuple = (8, 8)) -> np.ndarray:
    """
    Applies CLAHE on the L (lightness) channel in CIELAB space to normalize snow glare
    and low-contrast winter lighting while preserving color structure.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_chan)
    merged_lab = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)


def discover_and_process_images(raw_root: Path, out_root: Path):
    records = []
    seen_hashes = set()
    corrupted_count = 0
    duplicate_count = 0
    unmapped_count = 0

    for img_path in sorted(raw_root.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTS:
            continue

        raw_key = img_path.parent.name.strip().lower().replace(" ", "_")
        if raw_key not in LABEL_TO_RISK:
            unmapped_count += 1
            continue

        label = LABEL_TO_RISK[raw_key]
        img_bytes = img_path.read_bytes()
        md5_hash = hashlib.md5(img_bytes).hexdigest()

        if md5_hash in seen_hashes:
            duplicate_count += 1
            continue

        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            corrupted_count += 1
            continue

        seen_hashes.add(md5_hash)
        scene_group = infer_scene_group(img_path, img_bytes)

        roi_bgr = extract_roi(img_bgr, top_crop_ratio=0.25)
        clahe_bgr = apply_cielab_clahe(roi_bgr, clip_limit=2.0, tile_grid=(8, 8))

        sample_id = f"{label}_{md5_hash[:12]}.jpg"
        rel_raw = Path("raw_roi") / RISK_NAMES_TR[label] / sample_id
        rel_clahe = Path("clahe_roi") / RISK_NAMES_TR[label] / sample_id

        (out_root / rel_raw).parent.mkdir(parents=True, exist_ok=True)
        (out_root / rel_clahe).parent.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(str(out_root / rel_raw), roi_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(out_root / rel_clahe), clahe_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        records.append({
            "sample_id": sample_id,
            "label": label,
            "risk_name_tr": RISK_NAMES_TR[label],
            "raw_source_folder": img_path.parent.name,
            "scene_group": scene_group,
            "md5": md5_hash,
            "orig_height": int(img_bgr.shape[0]),
            "orig_width": int(img_bgr.shape[1]),
            "raw_roi_path": str(out_root / rel_raw),
            "clahe_roi_path": str(out_root / rel_clahe),
        })

    df = pd.DataFrame(records)
    audit_stats = {
        "valid_unique_samples": int(len(df)),
        "duplicates_removed": int(duplicate_count),
        "corrupted_skipped": int(corrupted_count),
        "unmapped_folders_skipped": int(unmapped_count),
    }
    return df, audit_stats


def create_leak_free_splits(df: pd.DataFrame, seed: int = 42):
    """
    Creates 70% Train / 15% Validation / 15% Test splits grouped by scene_group
    to prevent leakage across consecutive/related frames.
    """
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_val_idx, test_idx = next(gss_test.split(df, groups=df["scene_group"]))

    df_train_val = df.iloc[train_val_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].copy()
    df_test["split"] = "test"

    # 0.15 of total / 0.85 remaining ≈ 0.1765 of train_val
    val_ratio_of_tv = 0.15 / 0.85
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_ratio_of_tv, random_state=seed)
    train_idx, val_idx = next(gss_val.split(df_train_val, groups=df_train_val["scene_group"]))

    df_train = df_train_val.iloc[train_idx].copy()
    df_train["split"] = "train"

    df_val = df_train_val.iloc[val_idx].copy()
    df_val["split"] = "val"

    full_df = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # Verify zero group overlap across splits
    train_g = set(df_train["scene_group"])
    val_g = set(df_val["scene_group"])
    test_g = set(df_test["scene_group"])
    assert len(train_g & val_g) == 0, "Leakage detected between train and val!"
    assert len(train_g & test_g) == 0, "Leakage detected between train and test!"
    assert len(val_g & test_g) == 0, "Leakage detected between val and test!"

    return full_df


def main():
    print("Starting Day 1 dataset audit, ROI + CIELAB-CLAHE preprocessing, and split...")
    df, audit_stats = discover_and_process_images(RAW_DATA_DIR, PREP_DATA_DIR)

    if len(df) == 0:
        print(
            f"No valid images found yet in {RAW_DATA_DIR}.\n"
            f"Place class subfolders inside {RAW_DATA_DIR} (e.g., clear/, wet/, snow/, ice/ or 0/, 1/, 2/, 3/) "
            f"and re-run src/day1_prepare_data.py."
        )
        return

    split_df = create_leak_free_splits(df, seed=SEED)

    manifest_drive_path = PREP_DATA_DIR / "dataset_manifest.csv"
    manifest_git_path = META_DIR / "dataset_manifest_summary.csv"
    summary_git_path = META_DIR / "day1_audit_summary.json"

    split_df.to_csv(manifest_drive_path, index=False)

    # Save lightweight summary table (without personal Drive paths) for paper & GitHub
    paper_df = split_df[["sample_id", "label", "risk_name_tr", "raw_source_folder", "scene_group", "split", "orig_height", "orig_width"]]
    paper_df.to_csv(manifest_git_path, index=False)

    class_counts = (
        split_df.groupby(["split", "label", "risk_name_tr"])
        .size()
        .reset_index(name="count")
        .to_dict(orient="records")
    )

    summary = {
        "seed": SEED,
        "split_ratios_target": {"train": 0.70, "val": 0.15, "test": 0.15},
        "preprocessing": {
            "roi_top_crop_ratio": 0.25,
            "roi_output_size": [256, 256],
            "clahe_colorspace": "CIELAB_L_channel",
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid_size": [8, 8],
        },
        "audit_stats": audit_stats,
        "total_split_counts": split_df["split"].value_counts().to_dict(),
        "per_split_class_counts": class_counts,
        "group_leakage_verified": True,
    }

    with open(summary_git_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Day 1 complete! Summary saved to:", summary_git_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()