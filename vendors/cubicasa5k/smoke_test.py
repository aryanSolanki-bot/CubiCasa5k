"""
Smoke test: prove the CubiCasa5K pretrained checkpoint runs end to end
under a current PyTorch (no LMDB, no training pipeline, no GPU required).

Run from the CubiCasa5k repo root:
    .venv/bin/python vendors/cubicasa5k/smoke_test.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from floortrans.models import get_model
from floortrans.post_prosessing import split_prediction, get_polygons

HERE = Path(__file__).resolve().parent
IMAGE_PATH = HERE / "difference-between-2D-floor-plans-and-3d-floor-plans-1024x724.webp"
WEIGHTS_PATH = HERE / "model_best_val_loss_var.pkl"
OUTPUT_PATH = HERE / "smoke_test_output.png"

N_CLASSES = 44
SPLIT = [21, 12, 11]  # heatmaps, room classes, icon classes
ROOM_CLASSES = [
    "Background", "Outdoor", "Wall", "Kitchen", "Living Room", "Bed Room",
    "Bath", "Entry", "Railing", "Storage", "Garage", "Undefined",
]
ICON_CLASSES = [
    "No Icon", "Window", "Door", "Closet", "Electrical Applience", "Toilet",
    "Sink", "Sauna Bench", "Fire Place", "Bathtub", "Chimney",
]


def load_image(path):
    fplan = cv2.imread(str(path))
    if fplan is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    fplan = cv2.cvtColor(fplan, cv2.COLOR_BGR2RGB)
    height, width = fplan.shape[:2]

    # Same preprocessing as floortrans/loaders/svg_loader.py: CHW + normalize to [-1, 1]
    fplan = np.moveaxis(fplan, -1, 0).astype(np.float32)
    fplan = 2 * (fplan / 255.0) - 1

    tensor = torch.tensor(fplan).unsqueeze(0)  # (1, 3, H, W)
    return tensor, (height, width)


def load_model(weights_path):
    model = get_model("hg_furukawa_original", 51)
    # The pretrained head was fine-tuned to 44 output classes, not the 51 the
    # base architecture defaults to - swap the head before loading weights.
    model.conv4_ = torch.nn.Conv2d(256, N_CLASSES, bias=True, kernel_size=1)
    model.upsample = torch.nn.ConvTranspose2d(N_CLASSES, N_CLASSES, kernel_size=4, stride=4)

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def main():
    print(f"Loading image: {IMAGE_PATH}")
    image, (height, width) = load_image(IMAGE_PATH)
    print(f"Image tensor shape: {tuple(image.shape)}")

    print(f"Loading model weights: {WEIGHTS_PATH}")
    model = load_model(WEIGHTS_PATH)
    print("Model loaded.")

    # Single forward pass, no rotation-averaging TTA - this is a plumbing
    # check, not an accuracy run.
    with torch.no_grad():
        prediction = model(image)
    print(f"Raw prediction shape: {tuple(prediction.shape)}")

    prediction = F.interpolate(
        prediction, size=(height, width), mode="bilinear", align_corners=True
    )

    rooms_pred = F.softmax(prediction[0, 21:21 + 12], 0).numpy()
    rooms_pred = np.argmax(rooms_pred, axis=0)
    icons_pred = F.softmax(prediction[0, 21 + 12:], 0).numpy()
    icons_pred = np.argmax(icons_pred, axis=0)

    print("\nRoom class pixel counts:")
    for idx, count in zip(*np.unique(rooms_pred, return_counts=True)):
        print(f"  {ROOM_CLASSES[idx]:>20}: {count}")

    print("\nIcon class pixel counts:")
    for idx, count in zip(*np.unique(icons_pred, return_counts=True)):
        print(f"  {ICON_CLASSES[idx]:>20}: {count}")

    heatmaps, rooms, icons = split_prediction(prediction, (height, width), SPLIT)
    polygons, types, room_polygons, room_types = get_polygons(
        (heatmaps, rooms, icons), 0.2, [1, 2]
    )

    print(f"\nwall/opening polygons: {len(polygons)}")
    for t in types:
        label = ICON_CLASSES[t["class"]] if t["type"] == "icon" else t["type"]
        print(f"  - {t['type']}: {label}")

    print(f"room polygons: {len(room_polygons)}")
    for t in room_types:
        print(f"  - {ROOM_CLASSES[t['class']]}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        axes[0].imshow(rooms_pred)
        axes[0].set_title("Room segmentation")
        axes[0].axis("off")
        axes[1].imshow(icons_pred)
        axes[1].set_title("Icon segmentation")
        axes[1].axis("off")
        plt.tight_layout()
        plt.savefig(OUTPUT_PATH, dpi=150)
        print(f"\nSaved visualization to: {OUTPUT_PATH}")
    except ImportError:
        print("\nmatplotlib not installed, skipping visualization.")

    print("\nSmoke test passed: model loaded and ran end to end.")


if __name__ == "__main__":
    main()
