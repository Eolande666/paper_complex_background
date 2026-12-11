#!/usr/bin/env python3
"""Build Fig. 5 from the real 00118 source pair and an existing blend sample."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
POISSON = WORKSPACE / "poisson_image_editing"
SOURCE_IMAGE = POISSON / "foreground" / "images" / "00118.jpg"
SOURCE_MASK = POISSON / "foreground" / "masks_sam_prompted" / "00118.png"
BACKGROUND = (
    POISSON
    / "backgrounds"
    / "m0_res0_static_yolo_640"
    / "static_yolo640_s0207_t00_x0000_y0000.jpg"
)
BLENDED = POISSON / "output" / "drone_poisson_15000" / "images" / "train" / "010427.jpg"
LABEL = POISSON / "output" / "drone_poisson_15000" / "labels" / "train" / "010427.txt"
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "paper_figures"
OUTPUT = OUTPUT_DIR / "fig5_00118_process.jpg"
PROVENANCE = OUTPUT_DIR / "fig5_00118_process.json"

PANEL = 640
GUTTER = 12
BOX_COLOUR = (0, 0, 235)


def read_colour(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def centre_square(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    side = min(height, width)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return image[y1 : y1 + side, x1 : x1 + side]


def fit_panel(image: np.ndarray) -> np.ndarray:
    image = centre_square(image)
    return cv2.resize(image, (PANEL, PANEL), interpolation=cv2.INTER_AREA)


def read_box() -> tuple[int, int, int, int]:
    values = LABEL.read_text(encoding="utf-8").strip().split()
    if len(values) != 5:
        raise ValueError(f"Expected one YOLO label in {LABEL}")
    _, cx, cy, width, height = map(float, values)
    x1 = round((cx - width / 2) * PANEL)
    y1 = round((cy - height / 2) * PANEL)
    x2 = round((cx + width / 2) * PANEL)
    y2 = round((cy + height / 2) * PANEL)
    return x1, y1, x2, y2


def zoom_target(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    centre_x = (x1 + x2) // 2
    centre_y = (y1 + y2) // 2
    crop_side = max(150, 4 * max(x2 - x1, y2 - y1))
    left = max(0, min(PANEL - crop_side, centre_x - crop_side // 2))
    top = max(0, min(PANEL - crop_side, centre_y - crop_side // 2))
    crop = image[top : top + crop_side, left : left + crop_side].copy()
    local_box = (x1 - left, y1 - top, x2 - left, y2 - top)
    cv2.rectangle(
        crop,
        (local_box[0], local_box[1]),
        (local_box[2], local_box[3]),
        BOX_COLOUR,
        2,
        cv2.LINE_AA,
    )
    return cv2.resize(crop, (PANEL, PANEL), interpolation=cv2.INTER_CUBIC)


def main() -> None:
    source = read_colour(SOURCE_IMAGE)
    mask = cv2.imread(str(SOURCE_MASK), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(SOURCE_MASK)
    background = read_colour(BACKGROUND)
    blended = read_colour(BLENDED)
    box = read_box()

    source_panel = fit_panel(source)
    mask_panel = fit_panel(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
    background_panel = fit_panel(background)
    blended_panel = fit_panel(blended)
    cv2.rectangle(
        blended_panel,
        (box[0], box[1]),
        (box[2], box[3]),
        BOX_COLOUR,
        4,
        cv2.LINE_AA,
    )
    zoom_panel = zoom_target(blended, box)

    panels = [source_panel, mask_panel, background_panel, blended_panel, zoom_panel]
    canvas_width = PANEL * len(panels) + GUTTER * (len(panels) - 1)
    canvas = np.full((PANEL, canvas_width, 3), 255, dtype=np.uint8)
    for index, panel in enumerate(panels):
        x = index * (PANEL + GUTTER)
        canvas[:, x : x + PANEL] = panel

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(OUTPUT), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise RuntimeError(f"Could not write {OUTPUT}")

    provenance = {
        "foreground_id": "00118",
        "source_image": str(SOURCE_IMAGE.resolve()),
        "source_mask": str(SOURCE_MASK.resolve()),
        "background": str(BACKGROUND.resolve()),
        "blended_sample": str(BLENDED.resolve()),
        "label": str(LABEL.resolve()),
        "bounding_box_xyxy": list(box),
        "panels": ["source image", "SAM mask", "background", "blend", "detail"],
        "ai_generated_content": False,
    }
    PROVENANCE.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"{OUTPUT}: {canvas_width}x{PANEL}")


if __name__ == "__main__":
    main()
