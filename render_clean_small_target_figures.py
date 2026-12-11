#!/usr/bin/env python3
"""Render clean, publication-style grids for the small-target experiment.

No words, labels, legends, or frame numbers are drawn inside the montages.
Rows and columns are explained only by the LaTeX captions.  White gutters are
used in the same way as the qualitative grids in the reference paper.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from motion_event_variants import MotionCompensatedThreeFrameDiffer


PROJECT = Path(__file__).resolve().parent
VIDEO = PROJECT / "input" / "recording_20260513_dianwangshipai.avi"
GT_CSV = PROJECT / "annotations" / "original_video_ground_truth" / "annotations.csv"
ROI_DIR = PROJECT / "output" / "final_results" / "roi_data"
SUPPRESSION_MASK = ROI_DIR / "three_frame_suppression_mask.png"
EVAL_ROOT = PROJECT / "output" / "final_results" / "metrics" / "reviewed_video_evaluation"
OURS_CSV = EVAL_ROOT / "cecm_yolov8n_epoch45_checkpoint" / "event_roi_predictions.csv"
CONTRAST_CSV = EVAL_ROOT / "uav_yolov8x_online" / "event_roi_predictions.csv"
OUTPUT = PROJECT / "output" / "final_results" / "figures" / "small_target_clean"

SUCCESS_FRAMES = (81, 100, 120, 132, 150)
TINY_SAMPLE_FRAMES = (60, 81, 100, 120, 150, 175)
SMALL_SAMPLE_FRAMES = (34, 36, 40, 45, 190, 197)
FAILURE_FRAMES = (34, 36, 38, 40, 45)
REQUIRED_FRAMES = sorted(
    set(SUCCESS_FRAMES) | set(TINY_SAMPLE_FRAMES) | set(SMALL_SAMPLE_FRAMES) | set(FAILURE_FRAMES)
)

CONFIDENCE = 0.25
CROP_SIDE = 720
PANEL_SIDE = 360
GUTTER = 8

# BGR colours.  The colour assignment is explained in the figure captions.
GT_COLOUR = (40, 205, 60)
OURS_COLOUR = (230, 190, 20)
CONTRAST_COLOUR = (20, 120, 245)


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


def read_video_frames(path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    needed = set(frame_indices)
    frames: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {path}")
    for frame_index in range(max(needed) + 1):
        ok, frame = capture.read()
        if not ok:
            break
        if frame_index in needed:
            frames[frame_index] = frame.copy()
    capture.release()
    missing = sorted(needed - set(frames))
    if missing:
        raise RuntimeError(f"Could not read frames: {missing}")
    return frames


def build_clean_event_frames(path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    needed = set(frame_indices)
    suppression = cv2.imread(str(SUPPRESSION_MASK), cv2.IMREAD_GRAYSCALE)
    if suppression is None:
        raise RuntimeError(f"Could not read {SUPPRESSION_MASK}")
    valid_motion = cv2.bitwise_not(suppression)
    differ = MotionCompensatedThreeFrameDiffer(
        threshold=12,
        blur_size=3,
        maximum_displacement=520.0,
    )
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {path}")
    results: dict[int, np.ndarray] = {}
    for frame_index in range(max(needed) + 1):
        ok, frame = capture.read()
        if not ok:
            break
        positive, negative = differ.detect(frame)
        positive = cv2.bitwise_and(positive, valid_motion)
        negative = cv2.bitwise_and(negative, valid_motion)
        if frame_index in needed:
            overlay = np.zeros_like(frame)
            overlay[positive > 0] = (55, 80, 255)
            overlay[negative > 0] = (255, 95, 45)
            results[frame_index] = cv2.addWeighted(frame, 1.0, overlay, 0.58, 0)
    capture.release()
    missing = sorted(needed - set(results))
    if missing:
        raise RuntimeError(f"Could not create event frames: {missing}")
    return results


def crop_bounds(box: dict[str, float], shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    height, width = shape[:2]
    center_x = (box["x1"] + box["x2"]) / 2.0
    center_y = (box["y1"] + box["y2"]) / 2.0
    x1 = int(round(center_x - CROP_SIDE / 2))
    y1 = int(round(center_y - CROP_SIDE / 2))
    x1 = min(max(0, x1), max(0, width - CROP_SIDE))
    y1 = min(max(0, y1), max(0, height - CROP_SIDE))
    return x1, y1, min(width, x1 + CROP_SIDE), min(height, y1 + CROP_SIDE)


def translate(box: dict[str, float], bounds: tuple[int, int, int, int]) -> dict[str, float]:
    x1, y1, _, _ = bounds
    return {
        "x1": box["x1"] - x1,
        "y1": box["y1"] - y1,
        "x2": box["x2"] - x1,
        "y2": box["y2"] - y1,
        "confidence": box.get("confidence", 1.0),
    }


def intersects(box: dict[str, float], bounds: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = bounds
    return box["x2"] > x1 and box["x1"] < x2 and box["y2"] > y1 and box["y1"] < y2


def draw_outline(image: np.ndarray, box: dict[str, float], colour: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    x1 = int(np.clip(round(box["x1"]), 0, width - 1))
    y1 = int(np.clip(round(box["y1"]), 0, height - 1))
    x2 = int(np.clip(round(box["x2"]), 0, width - 1))
    y2 = int(np.clip(round(box["y2"]), 0, height - 1))
    cv2.rectangle(image, (x1, y1), (x2, y2), colour, 4, cv2.LINE_AA)


def make_panel(
    frame: np.ndarray,
    gt: dict[str, float],
    boxes: list[dict[str, float]] | None = None,
    colour: tuple[int, int, int] | None = None,
) -> np.ndarray:
    bounds = crop_bounds(gt, frame.shape)
    x1, y1, x2, y2 = bounds
    crop = frame[y1:y2, x1:x2].copy()
    if boxes is not None and colour is not None:
        for box in boxes:
            if box.get("confidence", 1.0) >= CONFIDENCE and intersects(box, bounds):
                draw_outline(crop, translate(box, bounds), colour)
    return cv2.resize(crop, (PANEL_SIDE, PANEL_SIDE), interpolation=cv2.INTER_AREA)


def combine_grid(rows: list[list[np.ndarray]]) -> np.ndarray:
    if not rows or not rows[0]:
        raise ValueError("Grid is empty")
    row_count, column_count = len(rows), len(rows[0])
    height = row_count * PANEL_SIDE + (row_count - 1) * GUTTER
    width = column_count * PANEL_SIDE + (column_count - 1) * GUTTER
    grid = np.full((height, width, 3), 255, dtype=np.uint8)
    for row_index, row in enumerate(rows):
        if len(row) != column_count:
            raise ValueError("All grid rows must have the same number of panels")
        for column_index, panel in enumerate(row):
            y = row_index * (PANEL_SIDE + GUTTER)
            x = column_index * (PANEL_SIDE + GUTTER)
            grid[y : y + PANEL_SIDE, x : x + PANEL_SIDE] = panel
    return grid


def render_method_comparison(
    frames: dict[int, np.ndarray],
    event_frames: dict[int, np.ndarray],
    gt: dict[int, list[dict[str, float]]],
    ours: dict[int, list[dict[str, float]]],
    contrast: dict[int, list[dict[str, float]]],
    frame_indices: tuple[int, ...],
    output_name: str,
) -> Path:
    original_row: list[np.ndarray] = []
    event_row: list[np.ndarray] = []
    ours_row: list[np.ndarray] = []
    contrast_row: list[np.ndarray] = []
    for frame_index in frame_indices:
        target = gt[frame_index][0]
        original_row.append(make_panel(frames[frame_index], target, [target], GT_COLOUR))
        event_row.append(make_panel(event_frames[frame_index], target))
        ours_row.append(make_panel(frames[frame_index], target, ours.get(frame_index, []), OURS_COLOUR))
        contrast_row.append(
            make_panel(frames[frame_index], target, contrast.get(frame_index, []), CONTRAST_COLOUR)
        )
    grid = combine_grid([original_row, event_row, ours_row, contrast_row])
    path = OUTPUT / output_name
    cv2.imwrite(str(path), grid)
    return path


def render_scale_samples(
    frames: dict[int, np.ndarray],
    gt: dict[int, list[dict[str, float]]],
) -> Path:
    rows: list[list[np.ndarray]] = []
    for frame_indices in (TINY_SAMPLE_FRAMES, SMALL_SAMPLE_FRAMES):
        row: list[np.ndarray] = []
        for frame_index in frame_indices:
            target = gt[frame_index][0]
            row.append(make_panel(frames[frame_index], target, [target], GT_COLOUR))
        rows.append(row)
    grid = combine_grid(rows)
    path = OUTPUT / "fig_small_target_scale_samples.png"
    cv2.imwrite(str(path), grid)
    return path


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    gt = read_boxes(GT_CSV)
    ours = read_boxes(OURS_CSV)
    contrast = read_boxes(CONTRAST_CSV)
    frames = read_video_frames(VIDEO, REQUIRED_FRAMES)
    event_frames = build_clean_event_frames(VIDEO, REQUIRED_FRAMES)

    outputs = [
        render_scale_samples(frames, gt),
        render_method_comparison(
            frames,
            event_frames,
            gt,
            ours,
            contrast,
            SUCCESS_FRAMES,
            "fig_tiny_qualitative_comparison.png",
        ),
        render_method_comparison(
            frames,
            event_frames,
            gt,
            ours,
            contrast,
            FAILURE_FRAMES,
            "fig_small_transition_failure.png",
        ),
    ]
    for output in outputs:
        image = cv2.imread(str(output))
        print(f"{output}: {image.shape[1]}x{image.shape[0]}")


if __name__ == "__main__":
    main()
