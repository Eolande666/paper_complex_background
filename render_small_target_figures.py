#!/usr/bin/env python3
"""Render publication-ready qualitative figures for the small-target study.

The script consumes only the reviewed ground truth, the frozen three-frame ROI
file, and saved predictions.  It never reruns either detector, so the figures
remain exactly aligned with the metrics reported by ``evaluate_small_targets``.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parent
VIDEO = PROJECT / "input" / "recording_20260513_dianwangshipai.avi"
EVENT_VIDEO = (
    PROJECT / "output" / "final_results" / "00_three_frame_roi_positive_negative_events.mp4"
)
GT_CSV = PROJECT / "annotations" / "original_video_ground_truth" / "annotations.csv"
ROI_CSV = (
    PROJECT
    / "output"
    / "final_results"
    / "roi_data"
    / "three_frame_paired_watch_rois.csv"
)
EVAL_ROOT = (
    PROJECT / "output" / "final_results" / "metrics" / "reviewed_video_evaluation"
)
OURS_CSV = EVAL_ROOT / "cecm_yolov8n_epoch45_checkpoint" / "event_roi_predictions.csv"
CONTRAST_CSV = EVAL_ROOT / "uav_yolov8x_online" / "event_roi_predictions.csv"
OUTPUT = PROJECT / "output" / "final_results" / "figures" / "small_target"

CONFIDENCE = 0.25
TINY_FRAMES = (81, 150)
CONTEXT_FRAME = 120
TRANSITION_FRAME = 36

# BGR colours used by OpenCV.
WHITE = (248, 248, 248)
BLACK = (20, 20, 20)
GT_COLOUR = (80, 220, 80)
ROI_COLOUR = (0, 220, 255)
OURS_COLOUR = (255, 200, 0)
CONTRAST_COLOUR = (0, 130, 255)


def read_boxes(path: Path) -> dict[int, list[dict[str, float]]]:
    grouped: dict[int, list[dict[str, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row["frame_index"])].append(
                {
                    "x1": float(row["x1"]),
                    "y1": float(row["y1"]),
                    "x2": float(row["x2"]),
                    "y2": float(row["y2"]),
                    "confidence": float(row.get("confidence", 1.0)),
                }
            )
    return grouped


def read_rois(path: Path) -> dict[int, list[dict[str, float]]]:
    return read_boxes(path)


def get_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(f"Could not read frame {frame_index}")
    return frame


def intersection_over_union(a: dict[str, float], b: dict[str, float]) -> float:
    x1, y1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    x2, y2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    return intersection / max(1.0, area_a + area_b - intersection)


def target_size_at_640(box: dict[str, float]) -> float:
    width = max(0.0, box["x2"] - box["x1"]) / 6.0
    height = max(0.0, box["y2"] - box["y1"]) / 6.0
    return float(np.sqrt(width * height))


def crop_bounds(box: dict[str, float], image_shape: tuple[int, ...], side: int = 720) -> tuple[int, int, int, int]:
    height, width = image_shape[:2]
    center_x = (box["x1"] + box["x2"]) / 2.0
    center_y = (box["y1"] + box["y2"]) / 2.0
    x1 = int(round(center_x - side / 2))
    y1 = int(round(center_y - side / 2))
    x1 = min(max(0, x1), max(0, width - side))
    y1 = min(max(0, y1), max(0, height - side))
    return x1, y1, min(width, x1 + side), min(height, y1 + side)


def translate_box(box: dict[str, float], bounds: tuple[int, int, int, int]) -> dict[str, float]:
    x1, y1, _, _ = bounds
    return {
        "x1": box["x1"] - x1,
        "y1": box["y1"] - y1,
        "x2": box["x2"] - x1,
        "y2": box["y2"] - y1,
        "confidence": box.get("confidence", 1.0),
    }


def box_intersects_crop(box: dict[str, float], bounds: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bounds
    return box["x2"] > x1 and box["x1"] < x2 and box["y2"] > y1 and box["y1"] < y2


def draw_box(
    image: np.ndarray,
    box: dict[str, float],
    colour: tuple[int, int, int],
    label: str,
    thickness: int = 4,
) -> None:
    height, width = image.shape[:2]
    x1 = int(np.clip(round(box["x1"]), 0, width - 1))
    y1 = int(np.clip(round(box["y1"]), 0, height - 1))
    x2 = int(np.clip(round(box["x2"]), 0, width - 1))
    y2 = int(np.clip(round(box["y2"]), 0, height - 1))
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, thickness, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.72
    text_size, baseline = cv2.getTextSize(label, font, font_scale, 2)
    text_y = max(text_size[1] + 8, y1 - 8)
    cv2.rectangle(
        image,
        (x1, text_y - text_size[1] - 7),
        (min(width - 1, x1 + text_size[0] + 10), text_y + baseline + 2),
        colour,
        -1,
    )
    cv2.putText(image, label, (x1 + 5, text_y), font, font_scale, BLACK, 2, cv2.LINE_AA)


def panel_header(panel: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    bar_height = 70 if subtitle else 48
    canvas = np.full((panel.shape[0] + bar_height, panel.shape[1], 3), WHITE, dtype=np.uint8)
    canvas[bar_height:] = panel
    cv2.putText(canvas, title, (16, 30), cv2.FONT_HERSHEY_DUPLEX, 0.74, BLACK, 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (80, 80, 80), 1, cv2.LINE_AA)
    return canvas


def resize_square(image: np.ndarray, side: int = 520) -> np.ndarray:
    return cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)


def crop_panel(
    frame: np.ndarray,
    bounds: tuple[int, int, int, int],
    gt: dict[str, float],
    predictions: list[dict[str, float]],
    prediction_colour: tuple[int, int, int],
    prediction_label: str,
    show_gt: bool = True,
) -> np.ndarray:
    x1, y1, x2, y2 = bounds
    crop = frame[y1:y2, x1:x2].copy()
    if show_gt:
        draw_box(crop, translate_box(gt, bounds), GT_COLOUR, "GT", 4)
    for prediction in predictions:
        if prediction["confidence"] < CONFIDENCE or not box_intersects_crop(prediction, bounds):
            continue
        draw_box(
            crop,
            translate_box(prediction, bounds),
            prediction_colour,
            f"{prediction_label} {prediction['confidence']:.2f}",
            4,
        )
    return resize_square(crop)


def render_tiny_comparison(
    original: cv2.VideoCapture,
    events: cv2.VideoCapture,
    ground_truth: dict[int, list[dict[str, float]]],
    ours: dict[int, list[dict[str, float]]],
    contrast: dict[int, list[dict[str, float]]],
) -> Path:
    rows: list[np.ndarray] = []
    for frame_index in TINY_FRAMES:
        frame = get_frame(original, frame_index)
        event_frame = get_frame(events, frame_index)
        gt = ground_truth[frame_index][0]
        bounds = crop_bounds(gt, frame.shape)
        size = target_size_at_640(gt)

        rgb_panel = crop_panel(frame, bounds, gt, [], GT_COLOUR, "", show_gt=True)
        event_panel = crop_panel(event_frame, bounds, gt, [], ROI_COLOUR, "", show_gt=True)
        ours_panel = crop_panel(frame, bounds, gt, ours.get(frame_index, []), OURS_COLOUR, "E45")
        contrast_panel = crop_panel(
            frame, bounds, gt, contrast.get(frame_index, []), CONTRAST_COLOUR, "Contrast"
        )
        subtitle = f"frame {frame_index}; equivalent size={size:.1f} px"
        panels = [
            panel_header(rgb_panel, "RGB and reviewed GT", subtitle),
            panel_header(event_panel, "Three-frame event ROI", subtitle),
            panel_header(ours_panel, "Epoch45 + ROI", subtitle),
            panel_header(contrast_panel, "Contrast + ROI", subtitle),
        ]
        rows.append(cv2.hconcat(panels))

    body = cv2.vconcat(rows)
    footer = np.full((66, body.shape[1], 3), WHITE, dtype=np.uint8)
    legend = "green: reviewed GT    yellow/event overlay: candidate ROI    cyan: epoch45 prediction    orange: contrast prediction"
    cv2.putText(footer, legend, (24, 42), cv2.FONT_HERSHEY_DUPLEX, 0.67, BLACK, 2, cv2.LINE_AA)
    output = cv2.vconcat([body, footer])
    path = OUTPUT / "fig_tiny_qualitative_comparison.png"
    cv2.imwrite(str(path), output)
    return path


def render_roi_context(
    original: cv2.VideoCapture,
    events: cv2.VideoCapture,
    ground_truth: dict[int, list[dict[str, float]]],
    rois: dict[int, list[dict[str, float]]],
) -> Path:
    frame_index = CONTEXT_FRAME
    frame = get_frame(original, frame_index)
    event_frame = get_frame(events, frame_index)
    gt = ground_truth[frame_index][0]
    size = target_size_at_640(gt)

    annotated = frame.copy()
    for index, roi in enumerate(rois.get(frame_index, []), 1):
        draw_box(annotated, roi, ROI_COLOUR, f"ROI {index}", 7)
    draw_box(annotated, gt, GT_COLOUR, "reviewed GT", 8)

    full_width = 1040
    full_height = int(round(frame.shape[0] * full_width / frame.shape[1]))
    left = cv2.resize(annotated, (full_width, full_height), interpolation=cv2.INTER_AREA)
    right = cv2.resize(event_frame, (full_width, full_height), interpolation=cv2.INTER_AREA)
    left = panel_header(left, "RGB frame with all candidate ROIs", f"frame {frame_index}; equivalent size={size:.1f} px")
    right = panel_header(right, "Positive/negative events and paired watch ROIs", "candidate generation only; YOLO receives RGB crops")
    body = cv2.hconcat([left, right])

    bounds = crop_bounds(gt, frame.shape)
    zoom_rgb = crop_panel(frame, bounds, gt, [], GT_COLOUR, "")
    zoom_event = crop_panel(event_frame, bounds, gt, [], ROI_COLOUR, "")
    zoom_rgb = panel_header(zoom_rgb, "RGB target crop", f"{bounds[2]-bounds[0]}x{bounds[3]-bounds[1]} source pixels")
    zoom_event = panel_header(zoom_event, "Event-guided crop", "same spatial support")
    spacer_width = max(0, body.shape[1] - zoom_rgb.shape[1] - zoom_event.shape[1])
    spacer = np.full((zoom_rgb.shape[0], spacer_width, 3), WHITE, dtype=np.uint8)
    zoom_row = cv2.hconcat([zoom_rgb, spacer, zoom_event])
    output = cv2.vconcat([body, zoom_row])
    path = OUTPUT / "fig_roi_coverage_example.png"
    cv2.imwrite(str(path), output)
    return path


def render_transition_failure(
    original: cv2.VideoCapture,
    events: cv2.VideoCapture,
    ground_truth: dict[int, list[dict[str, float]]],
    ours: dict[int, list[dict[str, float]]],
    contrast: dict[int, list[dict[str, float]]],
) -> Path:
    frame_index = TRANSITION_FRAME
    frame = get_frame(original, frame_index)
    event_frame = get_frame(events, frame_index)
    gt = ground_truth[frame_index][0]
    bounds = crop_bounds(gt, frame.shape)
    size = target_size_at_640(gt)

    ours_candidates = [p for p in ours.get(frame_index, []) if p["confidence"] >= CONFIDENCE]
    contrast_candidates = [p for p in contrast.get(frame_index, []) if p["confidence"] >= CONFIDENCE]
    ours_iou = max((intersection_over_union(p, gt) for p in ours_candidates), default=0.0)
    contrast_iou = max((intersection_over_union(p, gt) for p in contrast_candidates), default=0.0)

    panels = [
        panel_header(
            crop_panel(frame, bounds, gt, [], GT_COLOUR, ""),
            "RGB and reviewed GT",
            f"frame {frame_index}; 16-32 px transition; size={size:.1f} px",
        ),
        panel_header(
            crop_panel(event_frame, bounds, gt, [], ROI_COLOUR, ""),
            "Three-frame event ROI",
            "target is covered, but scale changes quickly",
        ),
        panel_header(
            crop_panel(frame, bounds, gt, ours_candidates, OURS_COLOUR, "E45"),
            "Epoch45 + ROI",
            f"best IoU={ours_iou:.2f} (miss at IoU 0.50)",
        ),
        panel_header(
            crop_panel(frame, bounds, gt, contrast_candidates, CONTRAST_COLOUR, "Contrast"),
            "Contrast + ROI",
            f"best IoU={contrast_iou:.2f} (true positive)",
        ),
    ]
    body = cv2.hconcat(panels)
    footer = np.full((68, body.shape[1], 3), WHITE, dtype=np.uint8)
    cv2.putText(
        footer,
        "Representative failure retained for transparency: epoch45 localization degrades in the 16-32 px scale-transition interval.",
        (24, 43),
        cv2.FONT_HERSHEY_DUPLEX,
        0.64,
        BLACK,
        2,
        cv2.LINE_AA,
    )
    output = cv2.vconcat([body, footer])
    path = OUTPUT / "fig_small_transition_failure.png"
    cv2.imwrite(str(path), output)
    return path


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ground_truth = read_boxes(GT_CSV)
    rois = read_rois(ROI_CSV)
    ours = read_boxes(OURS_CSV)
    contrast = read_boxes(CONTRAST_CSV)
    original = cv2.VideoCapture(str(VIDEO))
    events = cv2.VideoCapture(str(EVENT_VIDEO))
    if not original.isOpened() or not events.isOpened():
        raise RuntimeError("Could not open the source and event-ROI videos")

    paths = [
        render_tiny_comparison(original, events, ground_truth, ours, contrast),
        render_roi_context(original, events, ground_truth, rois),
        render_transition_failure(original, events, ground_truth, ours, contrast),
    ]
    original.release()
    events.release()
    for path in paths:
        image = cv2.imread(str(path))
        print(f"{path}: {image.shape[1]}x{image.shape[0]}")


if __name__ == "__main__":
    main()
