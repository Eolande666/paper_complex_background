#!/usr/bin/env python3
"""Prepare real-video raster panels for the Chapter 4 experimental figures.

The script intentionally uses no learned background model.  It extracts three
consecutive RGB frames, forms signed two-frame events, and then retains events
that also have temporal support in the preceding interval.  All labels and
boxes are added later as vector objects in the PDF builder.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "input" / "recording_20260513_dianwangshipai.avi"
ANNOTATIONS = ROOT / "annotations" / "original_video_ground_truth" / "annotations.csv"
OUT = ROOT / "tmp" / "pdfs" / "chapter4_assets"

FRAME_IDS = (27, 28, 29)
THRESHOLD = 12
MIN_AREA = 20


def load_annotations() -> dict[int, list[tuple[float, float, float, float]]]:
    result: dict[int, list[tuple[float, float, float, float]]] = {}
    with ANNOTATIONS.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            frame_id = int(row["frame_index"])
            result.setdefault(frame_id, []).append(
                tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
            )
    return result


def read_frames(frame_ids: tuple[int, ...]) -> dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO}")
    frames: dict[int, np.ndarray] = {}
    try:
        for frame_id in frame_ids:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {frame_id}")
            frames[frame_id] = frame
    finally:
        capture.release()
    return frames


def prepare_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(mask)
    for contour in contours:
        if cv2.contourArea(contour) >= MIN_AREA:
            cv2.drawContours(result, [contour], -1, 255, thickness=cv2.FILLED)
    return result


def signed_events(diff: np.ndarray, support: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    positive = np.where(diff >= THRESHOLD, 255, 0).astype(np.uint8)
    negative = np.where(diff <= -THRESHOLD, 255, 0).astype(np.uint8)
    if support is not None:
        positive = cv2.bitwise_and(positive, support)
        negative = cv2.bitwise_and(negative, support)
    return clean_mask(positive), clean_mask(negative)


def event_visual(positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    image = np.zeros((positive.shape[0], positive.shape[1], 3), dtype=np.uint8)
    image[positive > 0] = (0, 0, 255)
    image[negative > 0] = (255, 0, 0)
    overlap = cv2.bitwise_and(positive, negative)
    image[overlap > 0] = (255, 0, 255)
    return image


def fixed_crop_from_annotations(
    annotations: dict[int, list[tuple[float, float, float, float]]],
    width: int,
    height: int,
    crop_width: int = 720,
    crop_height: int = 540,
) -> tuple[int, int, int, int]:
    boxes = [box for frame_id in FRAME_IDS for box in annotations[frame_id]]
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    center_x = int(round((x1 + x2) / 2))
    center_y = int(round((y1 + y2) / 2))
    crop_x1 = max(0, min(width - crop_width, center_x - crop_width // 2))
    crop_y1 = max(0, min(height - crop_height, center_y - crop_height // 2))
    return crop_x1, crop_y1, crop_x1 + crop_width, crop_y1 + crop_height


def crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return image[y1:y2, x1:x2]


def components_in_target(
    positive: np.ndarray,
    negative: np.ndarray,
    crop_box: tuple[int, int, int, int],
    target_box: tuple[float, float, float, float],
    maximum_components: int = 6,
) -> list[dict[str, int | float | str]]:
    """Return the dominant polarity-wise fragments belonging to the target.

    Positive and negative responses are intentionally labelled separately here.
    That preserves the disconnected event fragments which the clustering stage
    must associate, while the manually annotated target box excludes unrelated
    changes elsewhere in the crop.
    """
    crop_x1, crop_y1, _, _ = crop_box
    target_x1, target_y1, target_x2, target_y2 = target_box
    margin = 18
    local_target = (
        target_x1 - crop_x1 - margin,
        target_y1 - crop_y1 - margin,
        target_x2 - crop_x1 + margin,
        target_y2 - crop_y1 + margin,
    )
    result: list[dict[str, int | float | str]] = []
    for polarity, mask in (("positive", positive), ("negative", negative)):
        cropped = crop(mask, crop_box)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(cropped)
        for index in range(1, count):
            x, y, width, height, area = stats[index]
            if int(area) < MIN_AREA:
                continue
            center_x, center_y = centroids[index]
            if not (
                local_target[0] <= center_x <= local_target[2]
                and local_target[1] <= center_y <= local_target[3]
            ):
                continue
            result.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "width": int(width),
                    "height": int(height),
                    "area": int(area),
                    "center_x": float(center_x),
                    "center_y": float(center_y),
                    "polarity": polarity,
                }
            )
    result.sort(key=lambda item: int(item["area"]), reverse=True)
    return result[:maximum_components]


def motion_candidate_regions(
    positive: np.ndarray,
    negative: np.ndarray,
    width: int,
    height: int,
    minimum_side: int = 384,
    association_distance: float = 300.0,
) -> list[dict[str, int]]:
    """Cluster all retained events and convert them to low-overlap square ROIs."""
    combined = cv2.bitwise_or(positive, negative)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(combined)
    units: list[dict[str, int | float]] = []
    for index in range(1, count):
        x, y, component_width, component_height, area = stats[index]
        if int(area) < MIN_AREA:
            continue
        center_x, center_y = centroids[index]
        units.append(
            {
                "x1": int(x),
                "y1": int(y),
                "x2": int(x + component_width),
                "y2": int(y + component_height),
                "area": int(area),
                "center_x": float(center_x),
                "center_y": float(center_y),
            }
        )

    parent = list(range(len(units)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for left in range(len(units)):
        for right in range(left + 1, len(units)):
            distance = float(
                np.hypot(
                    float(units[left]["center_x"]) - float(units[right]["center_x"]),
                    float(units[left]["center_y"]) - float(units[right]["center_y"]),
                )
            )
            if distance <= association_distance:
                union(left, right)

    groups: dict[int, list[dict[str, int | float]]] = {}
    for index, unit in enumerate(units):
        groups.setdefault(find(index), []).append(unit)

    regions: list[dict[str, int]] = []
    for group in groups.values():
        union_x1 = min(int(unit["x1"]) for unit in group)
        union_y1 = min(int(unit["y1"]) for unit in group)
        union_x2 = max(int(unit["x2"]) for unit in group)
        union_y2 = max(int(unit["y2"]) for unit in group)
        side = max(minimum_side, union_x2 - union_x1 + 80, union_y2 - union_y1 + 80)
        side = int(np.ceil(side / 32.0) * 32)
        center_x = (union_x1 + union_x2) // 2
        center_y = (union_y1 + union_y2) // 2
        x1 = max(0, min(width - side, center_x - side // 2))
        y1 = max(0, min(height - side, center_y - side // 2))
        regions.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x1 + side,
                "y2": y1 + side,
                "event_area": sum(int(unit["area"]) for unit in group),
                "component_count": len(group),
            }
        )

    regions.sort(key=lambda region: region["x1"])
    # Shift horizontally overlapping regions apart when the event extents still
    # remain covered. This mirrors the low-overlap scheduling used for repeated
    # local detection while preserving every clustered event response.
    for index in range(1, len(regions)):
        previous = regions[index - 1]
        current = regions[index]
        vertical_overlap = min(previous["y2"], current["y2"]) - max(
            previous["y1"], current["y1"]
        )
        horizontal_overlap = previous["x2"] - current["x1"]
        if vertical_overlap > 0 and horizontal_overlap > 0:
            shift = min(horizontal_overlap + 8, width - current["x2"])
            current["x1"] += shift
            current["x2"] += shift

    regions.sort(key=lambda region: int(region["event_area"]), reverse=True)
    return regions


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    annotations = load_annotations()
    frames = read_frames(FRAME_IDS)
    height, width = frames[FRAME_IDS[0]].shape[:2]
    crop_box = fixed_crop_from_annotations(annotations, width, height)

    grays = [prepare_gray(frames[frame_id]) for frame_id in FRAME_IDS]
    previous_diff = grays[1].astype(np.int16) - grays[0].astype(np.int16)
    current_diff = grays[2].astype(np.int16) - grays[1].astype(np.int16)

    previous_motion = np.where(
        np.abs(previous_diff) >= THRESHOLD, 255, 0
    ).astype(np.uint8)
    current_motion = np.where(
        np.abs(current_diff) >= THRESHOLD, 255, 0
    ).astype(np.uint8)
    temporal_support = clean_mask(cv2.bitwise_and(previous_motion, current_motion))

    two_positive, two_negative = signed_events(current_diff)
    three_positive, three_negative = signed_events(current_diff, temporal_support)
    two_visual = event_visual(two_positive, two_negative)
    three_visual = event_visual(three_positive, three_negative)
    three_overlay = cv2.addWeighted(
        frames[FRAME_IDS[-1]], 1.0, three_visual, 0.72, 0.0
    )
    motion_regions = motion_candidate_regions(
        three_positive, three_negative, width, height
    )

    # Keep the complete 16:9 field of view in the paper figure while using a
    # print-appropriate embedded resolution to avoid XeLaTeX compile timeouts.
    display_size = (width // 2, height // 2)

    for frame_id in FRAME_IDS:
        display_frame = cv2.resize(
            frames[frame_id], display_size, interpolation=cv2.INTER_AREA
        )
        cv2.imwrite(
            str(OUT / f"full_frame_{frame_id:04d}.jpg"),
            display_frame,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )
        cv2.imwrite(str(OUT / f"frame_{frame_id:04d}.png"), crop(frames[frame_id], crop_box))
    cv2.imwrite(
        str(OUT / "full_two_frame_events.png"),
        cv2.resize(two_visual, display_size, interpolation=cv2.INTER_NEAREST),
    )
    cv2.imwrite(
        str(OUT / "full_three_frame_events.png"),
        cv2.resize(three_visual, display_size, interpolation=cv2.INTER_NEAREST),
    )
    cv2.imwrite(
        str(OUT / "full_three_frame_overlay.jpg"),
        cv2.resize(three_overlay, display_size, interpolation=cv2.INTER_AREA),
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    display_frame = cv2.resize(
        frames[FRAME_IDS[-1]], display_size, interpolation=cv2.INTER_AREA
    )
    display_events = cv2.resize(
        three_visual, display_size, interpolation=cv2.INTER_NEAREST
    )
    event_pixels = display_events.max(axis=2) > 0
    event_pixels = cv2.dilate(
        event_pixels.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), iterations=1
    ) > 0
    thick_events = cv2.dilate(display_events, np.ones((3, 3), dtype=np.uint8), iterations=1)
    candidate_overlay = display_frame.copy()
    candidate_overlay[event_pixels] = thick_events[event_pixels]
    cv2.imwrite(
        str(OUT / "full_candidate_event_overlay.jpg"),
        candidate_overlay,
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    cv2.imwrite(str(OUT / "two_frame_events.png"), crop(two_visual, crop_box))
    cv2.imwrite(str(OUT / "three_frame_events.png"), crop(three_visual, crop_box))
    cv2.imwrite(
        str(OUT / "three_frame_overlay.jpg"),
        crop(three_overlay, crop_box),
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )

    # Treat positive and negative responses near the annotated target as
    # separate fragment units.  The experiment then demonstrates how the
    # clustering stage reunites them into one object-level proposal.
    components = components_in_target(
        three_positive,
        three_negative,
        crop_box,
        annotations[FRAME_IDS[-1]][0],
    )
    if len(components) < 2:
        raise RuntimeError("The selected example does not contain fragmented event components")

    component_x1 = min(int(item["x"]) for item in components)
    component_y1 = min(int(item["y"]) for item in components)
    component_x2 = max(int(item["x"]) + int(item["width"]) for item in components)
    component_y2 = max(int(item["y"]) + int(item["height"]) for item in components)
    context = 34
    event_union = {
        "x1": max(0, component_x1 - context),
        "y1": max(0, component_y1 - context),
        "x2": min(crop_box[2] - crop_box[0], component_x2 + context),
        "y2": min(crop_box[3] - crop_box[1], component_y2 + context),
    }

    side = 384
    center_x = (event_union["x1"] + event_union["x2"]) // 2
    center_y = (event_union["y1"] + event_union["y2"]) // 2
    roi_x1 = max(0, min(crop_box[2] - crop_box[0] - side, center_x - side // 2))
    roi_y1 = max(0, min(crop_box[3] - crop_box[1] - side, center_y - side // 2))
    clustered_roi = {
        "x1": roi_x1,
        "y1": roi_y1,
        "x2": roi_x1 + side,
        "y2": roi_y1 + side,
    }
    clustered_roi_full = {
        "x1": crop_box[0] + clustered_roi["x1"],
        "y1": crop_box[1] + clustered_roi["y1"],
        "x2": crop_box[0] + clustered_roi["x2"],
        "y2": crop_box[1] + clustered_roi["y2"],
    }
    cv2.imwrite(
        str(OUT / "clustered_roi_rgb.jpg"),
        frames[FRAME_IDS[-1]][
            clustered_roi_full["y1"]:clustered_roi_full["y2"],
            clustered_roi_full["x1"]:clustered_roi_full["x2"],
        ],
        [cv2.IMWRITE_JPEG_QUALITY, 94],
    )
    for index, region in enumerate(motion_regions, start=1):
        cv2.imwrite(
            str(OUT / f"motion_roi_{index}.jpg"),
            frames[FRAME_IDS[-1]][
                region["y1"]:region["y2"], region["x1"]:region["x2"]
            ],
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )

    metadata = {
        "source_video": str(VIDEO),
        "frame_ids": list(FRAME_IDS),
        "threshold": THRESHOLD,
        "full_size": [width, height],
        "figure_full_size": list(display_size),
        "crop_box": list(crop_box),
        "crop_size": [crop_box[2] - crop_box[0], crop_box[3] - crop_box[1]],
        "components": components,
        "component_count": len(components),
        "event_union": event_union,
        "clustered_roi": clustered_roi,
        "clustered_roi_full": clustered_roi_full,
        "motion_regions": motion_regions,
    }
    (OUT / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
