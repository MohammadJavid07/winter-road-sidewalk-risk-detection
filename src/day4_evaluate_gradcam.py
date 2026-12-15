import json
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

REPO_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
DL_DIR = REPO_DIR / "outputs" / "day3_dl_baseline"
OUT_DIR = REPO_DIR / "outputs" / "day4_gradcam"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from day3_train_dl import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, build_model
from run_fast_colab import load_split


def get_target_layer(model: nn.Module) -> nn.Module:
    if hasattr(model, "layer4"):
        return model.layer4[-1]  # type: ignore[index]
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM.")
    return last_conv


def generate_gradcam(
    model: nn.Module,
    target_layer: nn.Module,
    img_rgb: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, int, float]:
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def fwd_hook(_module: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_module: nn.Module, _grad_in: tuple[torch.Tensor, ...], grad_out: tuple[torch.Tensor, ...]) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        x_chw = np.transpose(img_rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        x_norm = (x_chw - IMAGENET_MEAN) / IMAGENET_STD
        tensor_x = torch.from_numpy(x_norm).to(device).requires_grad_(True)

        model.zero_grad(set_to_none=True)
        logits = model(tensor_x)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        conf = float(probs[pred_idx].item())

        logits[0, pred_idx].backward()

        act = activations[-1][0]  # [C, H', W']
        grad = gradients[-1][0]  # [C, H', W']
        weights = torch.mean(grad, dim=(1, 2))  # [C]
        cam = torch.sum(weights[:, None, None] * act, dim=0)
        cam = torch.relu(cam).cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_resized = cv2.resize(cam, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        return cam_resized, pred_idx, conf
    finally:
        h1.remove()
        h2.remove()


def overlay_heatmap(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heatmap_bgr = cv2.applyColorMap(np.uint8(255.0 * np.clip(cam, 0.0, 1.0)), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_rgb.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def main() -> None:
    ckpt_path = DL_DIR / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(CLASS_NAMES)).to(device)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    target_layer = get_target_layer(model)
    X_test, y_test = load_split("test")

    selected_indices: list[int] = []
    for cls_id in range(len(CLASS_NAMES)):
        matches = np.where(y_test == cls_id)[0]
        if len(matches) > 0:
            selected_indices.append(int(matches[0]))

    fig, axes = plt.subplots(len(selected_indices), 2, figsize=(8, 3.2 * len(selected_indices)))
    if len(selected_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    summary_rows = []
    for row_idx, test_idx in enumerate(selected_indices):
        img_rgb = X_test[test_idx]
        true_cls = int(y_test[test_idx])
        cam, pred_cls, conf = generate_gradcam(model, target_layer, img_rgb, device)
        vis = overlay_heatmap(img_rgb, cam)

        axes[row_idx, 0].imshow(img_rgb)
        axes[row_idx, 0].set_title(f"True: {CLASS_NAMES[true_cls]}")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(vis)
        axes[row_idx, 1].set_title(f"Pred: {CLASS_NAMES[pred_cls]} ({conf:.2f})")
        axes[row_idx, 1].axis("off")

        sample_path = OUT_DIR / f"gradcam_class_{true_cls}.png"
        cv2.imwrite(str(sample_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        summary_rows.append({
            "test_index": test_idx,
            "true_class": true_cls,
            "pred_class": pred_cls,
            "confidence": round(conf, 4),
            "overlay_file": sample_path.name,
        })

    plt.tight_layout()
    grid_path = OUT_DIR / "gradcam_4class_grid.png"
    plt.savefig(grid_path, dpi=150)
    plt.close(fig)

    (OUT_DIR / "day4_gradcam_summary.json").write_text(
        json.dumps({"samples": summary_rows}, indent=2),
        encoding="utf-8",
    )
    print("Saved Grad-CAM grid & samples to:", OUT_DIR)


if __name__ == "__main__":
    main()
