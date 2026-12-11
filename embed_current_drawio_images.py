#!/usr/bin/env python3
"""Embed real project imagery into the user's current Draw.io framework."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
POISSON_ROOT = PROJECT_ROOT / "poisson_image_editing"
CURRENT_DRAWIO = ROOT / "output" / "system_flowchart" / "system_flowchart.drawio"
OUTPUT_DRAWIO = ROOT / "output" / "system_flowchart" / "system_flowchart_with_images.drawio"
ASSET_DIR = ROOT / "output" / "system_flowchart" / "embedded_assets"

BACKGROUND_PATH = Path(
    "/var/folders/85/0wcz8vkd2w524v5r7g41hb340000gn/T/"
    "codex-clipboard-ef255f80-34b4-40ba-963c-edd6afa9d6d3.jpg"
)
RGB_PATH = Path(
    "/var/folders/85/0wcz8vkd2w524v5r7g41hb340000gn/T/"
    "codex-clipboard-0d5a1628-c205-4ac3-acea-26cd5c96247d.png"
)
FOREGROUND_ID = "00161"
ONLINE_EVENT_STEM = "choice_07_frame_0177"
ONLINE_FRAME_INDEX = 177
ONLINE_DRONE_CENTER = (375, 380)
EXPERIMENT_PREDICTIONS = (
    ROOT
    / "output"
    / "final_results"
    / "metrics"
    / "reviewed_video_evaluation"
    / "cecm_yolov8n_epoch45_checkpoint"
    / "event_roi_predictions.csv"
)

sys.path.insert(0, str(POISSON_ROOT))
import poisson_blend  # noqa: E402

sys.path.insert(0, str(ROOT))
import render_system_flowchart as existing_assets  # noqa: E402
import make_three_frame_collage as collage_assets  # noqa: E402


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def fitted(image: Image.Image, size: tuple[int, int], centering=(0.5, 0.5)) -> Image.Image:
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=centering)


def subject_centered_preview(
    image: Image.Image,
    size: tuple[int, int],
    subject_center: tuple[float, float],
    crop_width: int,
) -> Image.Image:
    """Crop a zoomed local view, keeping the detected drone near image centre.

    The targets are close to the left image boundary, so a conventional
    centre-crop cannot move them appreciably. A tighter crop makes each drone
    the visual subject while retaining the original pixels and scene context.
    """
    target_aspect = size[0] / size[1]
    crop_width = min(crop_width, image.width)
    crop_height = min(image.height, max(1, round(crop_width / target_aspect)))
    crop_width = min(image.width, max(1, round(crop_height * target_aspect)))
    cx, cy = subject_center
    left = max(0, min(round(cx - crop_width / 2), image.width - crop_width))
    top = max(0, min(round(cy - crop_height / 2), image.height - crop_height))
    cropped = image.crop((left, top, left + crop_width, top + crop_height))
    return cropped.resize(size, Image.Resampling.LANCZOS)


def make_detection_frame(
    image: Image.Image,
    box: tuple[int, int, int, int],
    confidence: float,
) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    draw.rectangle(box, outline=(23, 192, 107), width=10)
    font_path = Path("/System/Library/Fonts/STHeiti Medium.ttc")
    label_font = ImageFont.truetype(str(font_path), 26) if font_path.exists() else ImageFont.load_default()
    label = f"drone {confidence:.2f}"
    text_box = draw.textbbox((0, 0), label, font=label_font)
    label_box = (box[0], max(0, box[1] - (text_box[3] - text_box[1] + 14)),
                 box[0] + text_box[2] - text_box[0] + 18, box[1])
    draw.rectangle(label_box, fill=(23, 192, 107))
    draw.text((label_box[0] + 9, label_box[1] + 5), label, fill="white", font=label_font)
    return annotated


def rectangle_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def best_experiment_prediction(
    frame_index: int,
    ground_truth: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float, float], float]:
    candidates: list[tuple[tuple[float, float, float, float], float]] = []
    with EXPERIMENT_PREDICTIONS.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if int(row["frame_index"]) != frame_index:
                continue
            box = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            candidates.append((box, float(row["confidence"])))
    if not candidates:
        raise KeyError(f"No experiment prediction available for frame {frame_index}")
    return max(candidates, key=lambda item: rectangle_iou(item[0], ground_truth))


def annotated_frame_crop(
    frame_index: int,
) -> tuple[Image.Image, tuple[int, int, int, int], float]:
    """Return annotation-centred RGB crop plus the matched real prediction."""
    annotation_path = ROOT / "annotations" / "original_video_ground_truth" / "annotations.csv"
    video_path = ROOT / "input" / "recording_20260513_dianwangshipai.avi"
    annotations = collage_assets.read_annotations(str(annotation_path))
    boxes = annotations.get(frame_index)
    if not boxes:
        raise KeyError(f"No ground-truth box available for frame {frame_index}")
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Unable to read frame {frame_index}")
    frame_h, frame_w = frame.shape[:2]
    crop_x1, crop_y1, crop_x2, crop_y2 = collage_assets.crop_box_from_annotations(boxes, frame_w, frame_h)
    rgb = cv2.cvtColor(frame[crop_y1:crop_y2, crop_x1:crop_x2], cv2.COLOR_BGR2RGB)
    ground_truth = (
        min(item[0] for item in boxes),
        min(item[1] for item in boxes),
        max(item[2] for item in boxes),
        max(item[3] for item in boxes),
    )
    prediction, confidence = best_experiment_prediction(frame_index, ground_truth)
    prediction_crop = tuple(
        round(value - (crop_x1 if index % 2 == 0 else crop_y1))
        for index, value in enumerate(prediction)
    )
    return Image.fromarray(rgb), prediction_crop, confidence


def data_uri(image: Image.Image, quality: int = 88) -> str:
    return existing_assets.data_uri(image, quality)


def make_foreground_preview() -> tuple[Image.Image, np.ndarray, np.ndarray]:
    image_path = POISSON_ROOT / "foreground" / "images" / f"{FOREGROUND_ID}.jpg"
    mask_path = POISSON_ROOT / "foreground" / "masks_sam_prompted" / f"{FOREGROUND_ID}.png"
    image, mask = poisson_blend.load_pair(str(image_path), str(mask_path))
    crop = poisson_blend.tight_crop(image, mask, pad=8)
    if crop is None:
        raise RuntimeError(f"Foreground {FOREGROUND_ID} has no usable mask")
    crop_bgr, crop_mask = crop

    left = fitted(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)), (470, 296))
    mask_pil = Image.fromarray(crop_mask)
    right_canvas = Image.new("RGB", (216, 296), "black")
    right = ImageOps.contain(mask_pil, (204, 284), method=Image.Resampling.NEAREST)
    right_canvas.paste(Image.merge("RGB", (right, right, right)), ((216 - right.width) // 2, (296 - right.height) // 2))

    preview = Image.new("RGB", (698, 296), "white")
    preview.paste(left, (0, 0))
    preview.paste(right_canvas, (482, 0))
    return preview, crop_bgr, crop_mask


def resize_pair(image: np.ndarray, mask: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    resized_image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return resized_image, resized_mask


def make_poisson_fusion(foreground: np.ndarray, mask: np.ndarray) -> tuple[Image.Image, Image.Image]:
    background = cv2.imread(str(BACKGROUND_PATH), cv2.IMREAD_COLOR)
    if background is None:
        raise FileNotFoundError(BACKGROUND_PATH)

    foreground, mask = resize_pair(foreground, mask, width=360)
    # Place the target in clear sky to the right of the main transmission tower.
    x, y = 1680, 510
    result = poisson_blend.poisson_paste(
        background,
        foreground,
        mask,
        x,
        y,
        cv2.MIXED_CLONE,
    )
    if result is None:
        raise RuntimeError("Poisson fusion failed")
    blended, box = result
    x1, y1, x2, y2 = box
    pad = 16
    boxed = blended.copy()
    cv2.rectangle(
        boxed,
        (max(0, x1 - pad), max(0, y1 - pad)),
        (min(boxed.shape[1] - 1, x2 + pad), min(boxed.shape[0] - 1, y2 + pad)),
        (54, 44, 225),
        12,
        cv2.LINE_AA,
    )
    boxed_rgb = Image.fromarray(cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB))
    preview = fitted(boxed_rgb, (784, 296), centering=(0.5, 0.31))
    return boxed_rgb, preview


def image_style(uri: str) -> str:
    return (
        "shape=image;html=1;imageAspect=0;aspect=fixed;"
        "strokeColor=#D9E2EC;strokeWidth=1;"
        f"image={uri};"
    )


def rewrite_style(
    style: str,
    changes: dict[str, str] | None = None,
    remove: set[str] | None = None,
) -> str:
    changes = changes or {}
    remove = remove or set()
    items: list[tuple[str, str | None]] = []
    for item in style.split(";"):
        if not item:
            continue
        if "=" not in item:
            items.append((item, None))
            continue
        key, value = item.split("=", 1)
        if key in remove or key in changes:
            continue
        items.append((key, value))
    items.extend(changes.items())
    return ";".join(key if value is None else f"{key}={value}" for key, value in items) + ";"


def replace_image(root: ET.Element, cell_id: str, image: Image.Image, quality: int = 88) -> None:
    cell = root.find(f".//mxCell[@id='{cell_id}']")
    if cell is None:
        raise KeyError(f"Missing Draw.io image cell: {cell_id}")
    cell.set("style", image_style(data_uri(image, quality)))


def save_asset(image: Image.Image, name: str, quality: int = 94) -> Path:
    path = ASSET_DIR / name
    image.save(path, format="JPEG", quality=quality, optimize=True, progressive=True)
    return path


def main() -> None:
    if not CURRENT_DRAWIO.exists():
        raise FileNotFoundError(CURRENT_DRAWIO)
    if not BACKGROUND_PATH.exists() or not RGB_PATH.exists():
        raise FileNotFoundError("One or more supplied source images are missing")

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    foreground_preview, foreground, mask = make_foreground_preview()
    fusion_full, fusion_preview = make_poisson_fusion(foreground, mask)

    background_preview = fitted(load_rgb(BACKGROUND_PATH), (698, 296), centering=(0.5, 0.22))
    rgb_preview = fitted(load_rgb(RGB_PATH), (580, 296), centering=(0.5, 0.5))
    event_preview = subject_centered_preview(
        existing_assets.event_asset(f"{ONLINE_EVENT_STEM}_events_black.png"),
        (628, 296),
        subject_center=ONLINE_DRONE_CENTER,
        crop_width=220,
    )
    roi_preview = subject_centered_preview(
        existing_assets.event_asset(f"{ONLINE_EVENT_STEM}_events_rgb.png"),
        (580, 316),
        subject_center=ONLINE_DRONE_CENTER,
        crop_width=220,
    )
    online_frame, online_box, online_confidence = annotated_frame_crop(ONLINE_FRAME_INDEX)
    local_preview = subject_centered_preview(
        online_frame,
        (580, 316),
        subject_center=((online_box[0] + online_box[2]) / 2, (online_box[1] + online_box[3]) / 2),
        crop_width=260,
    )
    result_preview = subject_centered_preview(
        make_detection_frame(online_frame, online_box, online_confidence),
        (496, 316),
        subject_center=((online_box[0] + online_box[2]) / 2, (online_box[1] + online_box[3]) / 2),
        crop_width=260,
    )

    save_asset(foreground_preview, f"foreground_{FOREGROUND_ID}_with_mask.jpg")
    save_asset(fusion_full, "poisson_fusion_boxed_full.jpg", quality=96)
    save_asset(fusion_preview, "poisson_fusion_boxed_preview.jpg", quality=95)
    save_asset(event_preview, "event_subject_centered.jpg")
    save_asset(roi_preview, "roi_subject_centered.jpg")
    save_asset(local_preview, "local_rgb_subject_centered.jpg")
    save_asset(result_preview, "result_subject_centered.jpg")

    tree = ET.parse(CURRENT_DRAWIO)
    root = tree.getroot()
    root.set("modified", datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"))
    roi_title = root.find(".//mxCell[@id='card-roi-title']")
    if roi_title is None:
        raise KeyError("Missing Draw.io title cell: card-roi-title")
    roi_title.set("value", "疑似无人机区域定位")

    graph_root = root.find(".//mxGraphModel/root")
    if graph_root is None:
        raise RuntimeError("Missing Draw.io graph root")
    rgb_subtitle = root.find(".//mxCell[@id='card-rgb-subtitle']")
    if rgb_subtitle is None:
        rgb_subtitle = ET.SubElement(
            graph_root,
            "mxCell",
            {
                "id": "card-rgb-subtitle",
                "value": "实拍背景图",
                "style": (
                    "text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;"
                    "overflow=hidden;align=left;verticalAlign=middle;fontFamily=PingFang SC;"
                    "fontSize=17;fontColor=#526175;fontStyle=0;spacing=0;"
                ),
                "vertex": "1",
                "parent": "1",
            },
        )
        ET.SubElement(
            rgb_subtitle,
            "mxGeometry",
            {"height": "27", "width": "284", "x": "1144", "y": "463", "as": "geometry"},
        )
    else:
        rgb_subtitle.set("value", "实拍背景图")

    for edge in root.findall(".//mxCell[@edge='1']"):
        style = edge.get("style", "")
        if "edgeStyle=orthogonalEdgeStyle" not in style:
            style += "edgeStyle=orthogonalEdgeStyle;"
        if "rounded=" not in style:
            style += "rounded=0;"
        edge.set(
            "style",
            rewrite_style(
                style,
                {"strokeColor": "#000000", "strokeWidth": "4", "dashed": "0"},
                {"dashPattern"},
            ),
        )

    for zone_id in ("zone-offline", "zone-online"):
        zone = root.find(f".//mxCell[@id='{zone_id}']")
        if zone is not None:
            zone.set("style", rewrite_style(zone.get("style", ""), {"dashed": "0"}, {"dashPattern"}))

    for pill_id in ("augment-pill", "model-load-pill", "feedback-pill"):
        pill = root.find(f".//mxCell[@id='{pill_id}']")
        if pill is not None:
            pill.set(
                "style",
                rewrite_style(
                    pill.get("style", ""),
                    {"fillColor": "none", "strokeColor": "none", "shadow": "0"},
                ),
            )

    text_positions = {
        "augment-text": ("505", "30"),
        "model-load-text": ("986", "28"),
        "feedback-text": ("1148", "28"),
    }
    for text_id, (y, height) in text_positions.items():
        text_cell = root.find(f".//mxCell[@id='{text_id}']")
        if text_cell is None:
            continue
        text_cell.set(
            "style",
            rewrite_style(text_cell.get("style", ""), {"fontColor": "#334155", "fontStyle": "0"}),
        )
        text_geometry = text_cell.find("mxGeometry")
        if text_geometry is not None:
            text_geometry.set("y", y)
            text_geometry.set("height", height)

    for cell in root.findall(".//mxCell"):
        value = cell.get("value")
        if value:
            cell.set(
                "value",
                value.replace(" · ", "，").replace("·", "，").replace("、", "，"),
            )

    model_edge = root.find(".//mxCell[@id='edge-model-local']")
    if model_edge is None:
        raise KeyError("Missing Draw.io edge: edge-model-local")
    model_edge.set(
        "style",
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
        "endArrow=block;endFill=1;strokeColor=#000000;strokeWidth=4;dashed=0;"
        "exitX=1;exitY=0.5;exitDx=0;exitDy=0;entryX=0;entryY=0.5;entryDx=0;entryDy=0;",
    )
    geometry = model_edge.find("mxGeometry")
    if geometry is None:
        geometry = ET.SubElement(model_edge, "mxGeometry", {"relative": "1", "as": "geometry"})
    for array in list(geometry.findall("Array[@as='points']")):
        geometry.remove(array)
    points = ET.SubElement(geometry, "Array", {"as": "points"})
    ET.SubElement(points, "mxPoint", {"x": "1438", "y": "1026"})
    ET.SubElement(points, "mxPoint", {"x": "1438", "y": "760"})
    replace_image(root, "card-bg-image", background_preview, 90)
    replace_image(root, "card-fg-image", foreground_preview, 90)
    replace_image(root, "card-fused-image", fusion_preview, 92)
    replace_image(root, "card-rgb-image", rgb_preview, 90)
    replace_image(root, "card-event-image", event_preview, 90)
    replace_image(root, "card-roi-image", roi_preview, 90)
    replace_image(root, "card-local-image", local_preview, 90)
    replace_image(root, "card-result-image", result_preview, 90)

    ET.indent(tree, space="  ")
    tree.write(OUTPUT_DRAWIO, encoding="utf-8", xml_declaration=True)
    print(OUTPUT_DRAWIO)
    print(ASSET_DIR / f"foreground_{FOREGROUND_ID}_with_mask.jpg")
    print(ASSET_DIR / "poisson_fusion_boxed_full.jpg")


if __name__ == "__main__":
    main()
