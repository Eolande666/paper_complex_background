#!/usr/bin/env python3
"""Render paper figures from complete, un-cropped frames of the real video.

Every raster panel is derived from the original 3840x2160 AVI frame.  The only
additions are reviewed ground-truth boxes or saved model predictions.  No
synthetic image content is created.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from render_clean_small_target_figures import (
    CONFIDENCE,
    CONTRAST_COLOUR,
    CONTRAST_CSV,
    GT_COLOUR,
    GT_CSV,
    OURS_COLOUR,
    OURS_CSV,
    VIDEO,
    read_boxes,
    read_video_frames,
)


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / "output" / "final_results" / "figures" / "small_target_fullframe"

# Three columns keep the original 16:9 composition visible in the two-column paper.
TINY_SAMPLE_FRAMES = (81, 120, 150)
SMALL_SAMPLE_FRAMES = (34, 40, 197)
SUCCESS_FRAMES = (81, 120, 150)
# Fig. 11 deliberately contains one correct detection and two misses.  None of
# the selected frames contains a false positive from the proposed model.
SMALL_RESULT_FRAMES = (34, 182, 190)
REQUIRED_FRAMES = sorted(
    set(TINY_SAMPLE_FRAMES)
    | set(SMALL_SAMPLE_FRAMES)
    | set(SUCCESS_FRAMES)
    | set(SMALL_RESULT_FRAMES)
)

PANEL_WIDTH = 960
PANEL_HEIGHT = 540
GUTTER = 10


def draw_fullframe_boxes(
    frame: np.ndarray,
    boxes: list[dict[str, float]],
    colour: tuple[int, int, int],
    label_kind: str,
) -> np.ndarray:
    result = frame.copy()
    height, width = result.shape[:2]
    for box in boxes:
        if box.get("confidence", 1.0) < CONFIDENCE:
            continue
        x1 = int(np.clip(round(box["x1"]), 0, width - 1))
        y1 = int(np.clip(round(box["y1"]), 0, height - 1))
        x2 = int(np.clip(round(box["x2"]), 0, width - 1))
        y2 = int(np.clip(round(box["y2"]), 0, height - 1))
        # Draw on the 4K source so the outline remains visible after reduction.
        cv2.rectangle(result, (x1, y1), (x2, y2), colour, 14, cv2.LINE_AA)
        label = "GT" if label_kind == "gt" else f"conf={box['confidence']:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2.2
        thickness = 5
        (text_width, text_height), baseline = cv2.getTextSize(
            label, font, font_scale, thickness
        )
        text_x = x1
        text_bottom = y1 - 12
        if text_bottom - text_height - baseline < 0:
            text_bottom = min(y2 + text_height + baseline + 12, height - baseline - 1)
        background_top = max(0, text_bottom - text_height - baseline - 12)
        background_bottom = min(height - 1, text_bottom + baseline + 7)
        background_right = min(width - 1, text_x + text_width + 20)
        cv2.rectangle(
            result,
            (text_x, background_top),
            (background_right, background_bottom),
            colour,
            -1,
            cv2.LINE_AA,
        )
        cv2.putText(
            result,
            label,
            (text_x + 10, text_bottom),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return result


def fullframe_panel(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] != 3840 or frame.shape[0] != 2160:
        raise ValueError(f"Expected a 3840x2160 source frame, got {frame.shape[1]}x{frame.shape[0]}")
    return cv2.resize(frame, (PANEL_WIDTH, PANEL_HEIGHT), interpolation=cv2.INTER_AREA)


def combine_grid(rows: list[list[np.ndarray]]) -> np.ndarray:
    if not rows or not rows[0]:
        raise ValueError("Grid is empty")
    columns = len(rows[0])
    width = columns * PANEL_WIDTH + (columns - 1) * GUTTER
    height = len(rows) * PANEL_HEIGHT + (len(rows) - 1) * GUTTER
    grid = np.full((height, width, 3), 255, dtype=np.uint8)
    for row_index, row in enumerate(rows):
        if len(row) != columns:
            raise ValueError("All rows must contain the same number of panels")
        for column_index, panel in enumerate(row):
            x = column_index * (PANEL_WIDTH + GUTTER)
            y = row_index * (PANEL_HEIGHT + GUTTER)
            grid[y : y + PANEL_HEIGHT, x : x + PANEL_WIDTH] = panel
    return grid


def write_figure(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise RuntimeError(f"Could not write {path}")


def render_scale_samples(
    frames: dict[int, np.ndarray],
    gt: dict[int, list[dict[str, float]]],
) -> Path:
    rows: list[list[np.ndarray]] = []
    for indices in (TINY_SAMPLE_FRAMES, SMALL_SAMPLE_FRAMES):
        rows.append(
            [
                fullframe_panel(
                    draw_fullframe_boxes(frames[index], gt[index], GT_COLOUR, "gt")
                )
                for index in indices
            ]
        )
    output = OUTPUT / "fig_small_target_scale_samples_fullframe.jpg"
    write_figure(output, combine_grid(rows))
    return output


def render_comparison(
    frames: dict[int, np.ndarray],
    gt: dict[int, list[dict[str, float]]],
    ours: dict[int, list[dict[str, float]]],
    contrast: dict[int, list[dict[str, float]]],
    indices: tuple[int, ...],
    filename: str,
) -> Path:
    original_row = [
        fullframe_panel(draw_fullframe_boxes(frames[index], gt[index], GT_COLOUR, "gt"))
        for index in indices
    ]
    ours_row = [
        fullframe_panel(
            draw_fullframe_boxes(frames[index], ours.get(index, []), OURS_COLOUR, "prediction")
        )
        for index in indices
    ]
    contrast_row = [
        fullframe_panel(
            draw_fullframe_boxes(
                frames[index], contrast.get(index, []), CONTRAST_COLOUR, "prediction"
            )
        )
        for index in indices
    ]
    output = OUTPUT / filename
    write_figure(output, combine_grid([original_row, ours_row, contrast_row]))
    return output


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    gt = read_boxes(GT_CSV)
    ours = read_boxes(OURS_CSV)
    contrast = read_boxes(CONTRAST_CSV)
    frames = read_video_frames(VIDEO, REQUIRED_FRAMES)
    outputs = [
        render_scale_samples(frames, gt),
        render_comparison(
            frames,
            gt,
            ours,
            contrast,
            SUCCESS_FRAMES,
            "fig_tiny_qualitative_comparison_noevent_conf.jpg",
        ),
        render_comparison(
            frames,
            gt,
            ours,
            contrast,
            SMALL_RESULT_FRAMES,
            "fig_small_mixed_comparison_noevent_conf.jpg",
        ),
    ]

    provenance = {
        "source_video": str(VIDEO.resolve()),
        "source_resolution": [3840, 2160],
        "ground_truth": str(GT_CSV.resolve()),
        "ours_predictions": str(OURS_CSV.resolve()),
        "contrast_predictions": str(CONTRAST_CSV.resolve()),
        "confidence_threshold": CONFIDENCE,
        "scale_sample_frames": {
            "tiny": list(TINY_SAMPLE_FRAMES),
            "small": list(SMALL_SAMPLE_FRAMES),
        },
        "success_frames": list(SUCCESS_FRAMES),
        "small_result_frames": list(SMALL_RESULT_FRAMES),
        "outputs": [str(path.resolve()) for path in outputs],
        "synthetic_image_content": False,
        "note": "Panels use complete original video frames; only ground truth or measured model predictions are added. Detection boxes include confidence labels.",
    }
    (OUTPUT / "figure_provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    for output in outputs:
        image = cv2.imread(str(output))
        print(f"{output}: {image.shape[1]}x{image.shape[0]}")


if __name__ == "__main__":
    main()
