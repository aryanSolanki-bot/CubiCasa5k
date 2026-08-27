"""
Full-pipeline visualization for the CubiCasa5k pretrained checkpoint.

Shows every stage from raw input to the final color-coded reference sheet:
  1. Raw input image
  2/3. Raw per-pixel room/icon segmentation (argmax over softmax - noisy,
       no geometric cleanup yet)
  4/5. Polygon-cleaned room/icon segmentation (after get_polygons() turns
       the pixel soup into clean rectangles/polygons)
  6. Final color-coded overlay on top of the original floor plan, with
     legend - this is the "reference sheet" meant to be shown in the UI
     and fed to downstream prompt/metadata generation.

Also writes a JSON metadata sidecar with every detected room/wall/icon as
a class + polygon, for the eventual /segment API response shape.

The reusable pieces (load_image*, get_model_cached, segment, render_overlay,
build_metadata) are imported by server.py so the web upload flow shares this
exact pipeline instead of duplicating it.

Run from the CubiCasa5k repo root:
    .venv/bin/python vendors/cubicasa5k/visualize.py [path/to/other/image.jpg]
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from floortrans.models import get_model
from floortrans.post_prosessing import split_prediction, get_polygons
from floortrans.plotting import discrete_cmap, polygons_to_image

HERE = Path(__file__).resolve().parent
DEFAULT_IMAGE_PATH = HERE / "difference-between-2D-floor-plans-and-3d-floor-plans-1024x724.webp"
WEIGHTS_PATH = HERE / "model_best_val_loss_var.pkl"
STAGES_OUTPUT = HERE / "visualize_stages.png"
OVERLAY_OUTPUT = HERE / "visualize_overlay.png"
METADATA_OUTPUT = HERE / "visualize_metadata.json"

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

_MODEL = None  # lazy singleton so the server doesn't reload weights per request


def _preprocess(raw_bgr):
    if raw_bgr is None:
        raise ValueError("Could not decode image")
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    height, width = raw_rgb.shape[:2]

    # Same preprocessing as floortrans/loaders/svg_loader.py: CHW + normalize to [-1, 1]
    fplan = np.moveaxis(raw_rgb, -1, 0).astype(np.float32)
    fplan = 2 * (fplan / 255.0) - 1
    tensor = torch.tensor(fplan).unsqueeze(0)  # (1, 3, H, W)
    return tensor, raw_rgb, (height, width)


def load_image(path):
    return _preprocess(cv2.imread(str(path)))


def load_image_from_bytes(data):
    arr = np.frombuffer(data, dtype=np.uint8)
    return _preprocess(cv2.imdecode(arr, cv2.IMREAD_COLOR))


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


def get_model_cached():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model(WEIGHTS_PATH)
    return _MODEL


def flatten_to_polygons(geom):
    # room_polygons entries are shapely geometries - usually Polygon, but
    # unary_union() can also yield MultiPolygon/GeometryCollection (e.g. a
    # degenerate/disjoint merge). Recurse down to the actual Polygon parts
    # and drop non-polygonal (Point/LineString) or empty pieces.
    if geom.is_empty:
        return []
    if hasattr(geom, "exterior"):
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for sub in geom.geoms for p in flatten_to_polygons(sub)]
    return []


def polygon_to_points(pol):
    # wall/icon/opening polygons are plain (N, 2) coordinate arrays.
    if hasattr(pol, "exterior"):
        return [list(pt) for pt in pol.exterior.coords]
    return np.asarray(pol).tolist()


def segment(image_tensor, height, width, model):
    with torch.no_grad():
        prediction = model(image_tensor)
    prediction = F.interpolate(
        prediction, size=(height, width), mode="bilinear", align_corners=True
    )

    rooms_raw = np.argmax(F.softmax(prediction[0, 21:21 + 12], 0).numpy(), axis=0)
    icons_raw = np.argmax(F.softmax(prediction[0, 21 + 12:], 0).numpy(), axis=0)

    heatmaps, rooms, icons = split_prediction(prediction, (height, width), SPLIT)
    polygons, types, room_polygons, room_types = get_polygons(
        (heatmaps, rooms, icons), 0.2, [1, 2]
    )
    rooms_poly, icons_poly = polygons_to_image(
        polygons, types, room_polygons, room_types, height, width
    )

    return {
        "rooms_raw": rooms_raw, "icons_raw": icons_raw,
        "rooms_poly": rooms_poly, "icons_poly": icons_poly,
        "polygons": polygons, "types": types,
        "room_polygons": room_polygons, "room_types": room_types,
    }


def legend_handles(room_cmap, icon_cmap):
    handles = [Patch(color=room_cmap.colors[i], label=f"Room: {name}")
               for i, name in enumerate(ROOM_CLASSES)]
    handles += [Patch(color=icon_cmap.colors[i], label=f"Icon: {name}")
                for i, name in enumerate(ICON_CLASSES)]
    return handles


def render_overlay(raw_rgb, rooms_poly, icons_poly, room_cmap, icon_cmap):
    overlay = raw_rgb.astype(np.float32) / 255.0
    room_rgba = room_cmap(rooms_poly.astype(int) / (len(ROOM_CLASSES) - 1))
    icon_rgba = icon_cmap(icons_poly.astype(int) / (len(ICON_CLASSES) - 1))
    room_mask = rooms_poly > 0
    icon_mask = icons_poly > 0
    alpha = 0.45
    overlay[room_mask] = (1 - alpha) * overlay[room_mask] + alpha * room_rgba[room_mask][:, :3]
    overlay[icon_mask] = (1 - alpha) * overlay[icon_mask] + alpha * icon_rgba[icon_mask][:, :3]

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.imshow(overlay)
    ax.axis("off")
    ax.set_title("Color-coded reference sheet")
    fig.legend(handles=legend_handles(room_cmap, icon_cmap), loc="center left",
               bbox_to_anchor=(1.0, 0.5), fontsize=8, frameon=False)
    return fig


def build_metadata(image_name, width, height, result):
    return {
        "image": image_name,
        "size": {"width": width, "height": height},
        "rooms": [
            {"class": ROOM_CLASSES[t["class"]], "polygon": polygon_to_points(part)}
            for p, t in zip(result["room_polygons"], result["room_types"])
            for part in flatten_to_polygons(p)
        ],
        "walls_and_openings": [
            {
                "type": t["type"],
                "class": ICON_CLASSES[t["class"]] if t["type"] == "icon" else t["type"],
                "polygon": polygon_to_points(p),
            }
            for p, t in zip(result["polygons"], result["types"])
        ],
    }


def main():
    image_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE_PATH

    discrete_cmap()  # registers the official CubiCasa5k 'rooms' / 'icons' colormaps
    room_cmap = plt.get_cmap("rooms")
    icon_cmap = plt.get_cmap("icons")

    print(f"Loading image: {image_path}")
    image, raw_rgb, (height, width) = load_image(image_path)

    print(f"Loading model weights: {WEIGHTS_PATH}")
    model = get_model_cached()

    result = segment(image, height, width, model)

    # ---- Panel figure: every stage side by side ----
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    axes[0, 0].imshow(raw_rgb)
    axes[0, 0].set_title("1. Raw input")
    axes[0, 1].imshow(result["rooms_raw"], cmap="rooms", vmin=0, vmax=len(ROOM_CLASSES) - 1)
    axes[0, 1].set_title("2. Raw room seg (per-pixel)")
    axes[0, 2].imshow(result["icons_raw"], cmap="icons", vmin=0, vmax=len(ICON_CLASSES) - 1)
    axes[0, 2].set_title("3. Raw icon seg (per-pixel)")

    axes[1, 0].axis("off")
    axes[1, 0].set_title("Legend")
    axes[1, 0].legend(handles=legend_handles(room_cmap, icon_cmap), loc="center",
                       fontsize=8, ncol=2, frameon=False)

    axes[1, 1].imshow(result["rooms_poly"], cmap="rooms", vmin=0, vmax=len(ROOM_CLASSES) - 1)
    axes[1, 1].set_title("4. Room seg (polygon-cleaned)")
    axes[1, 2].imshow(result["icons_poly"], cmap="icons", vmin=0, vmax=len(ICON_CLASSES) - 1)
    axes[1, 2].set_title("5. Icon seg (polygon-cleaned)")

    for ax in axes.flat:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(STAGES_OUTPUT, dpi=150)
    plt.close(fig)

    # ---- Final color-coded overlay on the original plan (the reference sheet) ----
    fig = render_overlay(raw_rgb, result["rooms_poly"], result["icons_poly"], room_cmap, icon_cmap)
    fig.savefig(OVERLAY_OUTPUT, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- Metadata sidecar: rooms/walls/icons as class + polygon ----
    metadata = build_metadata(image_path.name, width, height, result)
    METADATA_OUTPUT.write_text(json.dumps(metadata, indent=2))

    print(f"\nStages panel  -> {STAGES_OUTPUT}")
    print(f"Overlay sheet -> {OVERLAY_OUTPUT}")
    print(f"Metadata JSON -> {METADATA_OUTPUT}")
    print(f"\n{len(result['room_polygons'])} rooms, {len(result['polygons'])} walls/openings detected.")


if __name__ == "__main__":
    main()
