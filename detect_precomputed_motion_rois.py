#!/usr/bin/env python3
"""Run YOLO on optimized three-frame/watch crops from the original video."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from event_consistency import assess_event_consistency, event_integral
from event_roi_yolo_compare import (
    drone_class_ids,
    file_sha256,
    fixed_window,
    get_video_metadata,
    open_writer,
)
from motion_event_variants import (
    MotionCompensatedThreeFrameDiffer,
    ThreeFrameSignedDiffer,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_WEIGHTS = Path(
    "/Users/eolande/vscode_project/poisson_image_editing/training_runs/"
    "yolov8n_drone_mps_8800/weights/epoch40.pt"
)
DEFAULT_ROI_DIR = PROJECT_DIR / "output" / "three_frame_paired_negative_aligned"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "epoch40_three_frame_negative_aligned_yolo"
DEFAULT_THRESHOLDS = (0.25, 0.50, 0.60, 0.75)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument(
        "--model-label",
        default="",
        help="Short label used in output filenames and video headers.",
    )
    parser.add_argument(
        "--roi-csv",
        type=Path,
        default=DEFAULT_ROI_DIR / "three_frame_paired_watch_rois.csv",
    )
    parser.add_argument(
        "--suppression-mask",
        type=Path,
        default=DEFAULT_ROI_DIR / "three_frame_suppression_mask.png",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--global-iou", type=float, default=0.50)
    parser.add_argument("--model-batch", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=640)
    parser.add_argument(
        "--respect-roi-size",
        action="store_true",
        help="Use the exact dynamic ROI box instead of recentering a fixed crop.",
    )
    parser.add_argument(
        "--event-mode",
        choices=("intersection", "motion_compensated"),
        default="intersection",
    )
    parser.add_argument(
        "--negative-focus-size",
        type=int,
        default=0,
        help=(
            "For a larger dynamic event envelope, add an internal high-resolution "
            "view centered on its negative-event endpoint. Zero disables it."
        ),
    )
    parser.add_argument("--watch-min-conf", type=float, default=0.60)
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS)
    )
    return parser.parse_args()


def read_rois(path: Path) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row["frame_index"])].append(row)
    return dict(grouped)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rectangle_iou(first: list[float], second: list[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def rectangle_distance(first: list[float], second: list[float]) -> float:
    """Euclidean gap between rectangles; zero means they overlap."""
    horizontal = max(first[0] - second[2], second[0] - first[2], 0.0)
    vertical = max(first[1] - second[3], second[1] - first[3], 0.0)
    return float((horizontal * horizontal + vertical * vertical) ** 0.5)


def negative_bounds_from_row(row: dict) -> list[float] | None:
    required = ("negative_x1", "negative_y1", "negative_x2", "negative_y2")
    if not all(key in row and row[key] not in {"", None} for key in required):
        return None
    bounds = [float(row[key]) for key in required]
    if bounds[0] < 0 or bounds[1] < 0 or bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    return bounds


def align_box_to_negative_events(
    raw_xyxy: list[float],
    roi_row: dict,
    frame_width: int,
    frame_height: int,
) -> tuple[list[float], bool, float, list[float] | None]:
    """Return the event envelope relation for a YOLO localisation.

    The event endpoint is used to validate that a detection belongs to the
    moving region.  It must not replace or expand the RGB YOLO localisation:
    the negative-event trail can lag behind a fast/large target and would make
    the final object box systematically oversized or shifted.
    """
    negative_bounds = negative_bounds_from_row(roi_row)
    if negative_bounds is None:
        return raw_xyxy, True, 0.0, None
    distance = rectangle_distance(raw_xyxy, negative_bounds)
    roi_side = max(
        float(roi_row["x2"]) - float(roi_row["x1"]),
        float(roi_row["y2"]) - float(roi_row["y1"]),
    )
    near_same_object = distance <= max(96.0, 0.30 * roi_side)
    # Keep the YOLO box unchanged.  The event envelope is deliberately
    # not fused into the target box; the crop/ROI already contains it.
    return list(raw_xyxy), near_same_object, distance, negative_bounds


def global_nms(detections: list[dict], iou_threshold: float) -> list[dict]:
    kept = []
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        # A polarity-paired track represents one physical moving object.  Full
        # envelope and endpoint-focus views may produce adjacent partial boxes;
        # retain only the strongest box for that same tracked event group.
        if any(
            detection.get("track_id", -1) >= 0
            and detection.get("track_id") == existing.get("track_id")
            and detection.get("source_roi_index")
            == existing.get("source_roi_index")
            for existing in kept
        ):
            continue
        if any(
            rectangle_iou(detection["xyxy"], existing["xyxy"]) > iou_threshold
            for existing in kept
        ):
            continue
        kept.append(detection)
    return kept


def draw_detection(frame: np.ndarray, detection: dict) -> None:
    x1, y1, x2, y2 = (int(round(value)) for value in detection["xyxy"])
    temporal = detection["support_type"].startswith("watch")
    color = (0, 165, 255) if temporal else (0, 255, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)
    cv2.putText(
        frame,
        f"drone {detection['confidence']:.2f} {detection['support_type']}",
        (x1, max(30, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    weights = args.weights.resolve()
    model_label = args.model_label.strip() or weights.stem
    roi_csv = args.roi_csv.resolve()
    output_dir = args.output_dir.resolve()
    thresholds = tuple(sorted(set(args.thresholds)))
    inference_conf = min(thresholds)
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = get_video_metadata(video)
    rois_by_frame = read_rois(roi_csv)
    suppression_mask = cv2.imread(
        str(args.suppression_mask.resolve()), cv2.IMREAD_GRAYSCALE
    )
    if suppression_mask is None:
        raise FileNotFoundError(args.suppression_mask)
    valid_motion_mask = cv2.bitwise_not(suppression_mask)
    if args.event_mode == "motion_compensated":
        differ = MotionCompensatedThreeFrameDiffer(
            threshold=12,
            blur_size=3,
            maximum_displacement=520.0,
        )
        roi_variant = "three_frame_motion_compensated_polarity_paired_watch"
    else:
        differ = ThreeFrameSignedDiffer(mode="intersection", threshold=12, blur_size=3)
        roi_variant = "three_frame_intersection_watch"

    model = YOLO(str(weights))
    names = {int(key): str(value) for key, value in model.names.items()}
    class_ids = drone_class_ids(names)
    parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
    writers = {}
    stats = {}
    crop_label = "dynamic" if args.respect_roi_size else f"crop{args.crop_size}"
    file_variant = (
        "three_frame_paired"
        if args.event_mode == "motion_compensated"
        else "three_frame_watch"
    )
    for threshold in thresholds:
        name = f"{model_label}_{file_variant}_{crop_label}_conf_{threshold:.2f}.mp4"
        writers[threshold] = open_writer(
            output_dir / name,
            metadata["fps"],
            (metadata["width"], metadata["height"]),
        )
        stats[threshold] = {
            "detections": 0,
            "event_supported_detections": 0,
            "watch_supported_detections": 0,
            "frames_with_detections": 0,
            "confidences": [],
            "output_video": str((output_dir / name).resolve()),
        }

    capture = cv2.VideoCapture(str(video))
    frame_rows = []
    audit_rows = []
    detection_rows = []
    frame_index = 0
    total_crops = 0
    total_crop_area = 0
    maximum_frame_crop_area = 0
    crop_sides = []
    model_times_ms = []
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            positive, negative = differ.detect(frame)
            positive = cv2.bitwise_and(positive, valid_motion_mask)
            negative = cv2.bitwise_and(negative, valid_motion_mask)
            positive_integral = event_integral(positive)
            negative_integral = event_integral(negative)
            source_roi_rows = rois_by_frame.get(frame_index, [])
            roi_rows = []
            for source_roi_index, source_row in enumerate(source_roi_rows, start=1):
                source_x1 = int(source_row["x1"])
                source_y1 = int(source_row["y1"])
                source_x2 = int(source_row["x2"])
                source_y2 = int(source_row["y2"])
                if args.respect_roi_size:
                    x1 = max(0, min(metadata["width"], source_x1))
                    y1 = max(0, min(metadata["height"], source_y1))
                    x2 = max(x1 + 1, min(metadata["width"], source_x2))
                    y2 = max(y1 + 1, min(metadata["height"], source_y2))
                else:
                    center_x = (source_x1 + source_x2) / 2.0
                    center_y = (source_y1 + source_y2) / 2.0
                    x1, y1, x2, y2 = fixed_window(
                        center_x,
                        center_y,
                        metadata["width"],
                        metadata["height"],
                        args.crop_size,
                        args.crop_size,
                    )
                roi_rows.append(
                    {
                        **source_row,
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "source_roi_index": source_roi_index,
                        "inference_view": "full_event_envelope",
                        "draw_roi": True,
                    }
                )
                outer_width = x2 - x1
                outer_height = y2 - y1
                focus_size = args.negative_focus_size
                if (
                    args.respect_roi_size
                    and focus_size > 0
                    and source_row["source"] != "watch"
                    and outer_width >= focus_size
                    and outer_height >= focus_size
                    and (outer_width > focus_size or outer_height > focus_size)
                ):
                    local_negative = negative[y1:y2, x1:x2]
                    negative_y, negative_x = np.nonzero(local_negative)
                    if len(negative_x):
                        center_x = x1 + float(np.mean(negative_x))
                        center_y = y1 + float(np.mean(negative_y))
                        focus_x1 = int(round(center_x - focus_size / 2.0))
                        focus_y1 = int(round(center_y - focus_size / 2.0))
                        focus_x1 = min(max(focus_x1, x1), x2 - focus_size)
                        focus_y1 = min(max(focus_y1, y1), y2 - focus_size)
                        focus_x2 = focus_x1 + focus_size
                        focus_y2 = focus_y1 + focus_size
                        roi_rows.append(
                            {
                                **source_row,
                                "x1": focus_x1,
                                "y1": focus_y1,
                                "x2": focus_x2,
                                "y2": focus_y2,
                                "source_roi_index": source_roi_index,
                                "inference_view": "negative_endpoint_focus",
                                "draw_roi": False,
                            }
                        )
            crops = []
            for row in roi_rows:
                x1, y1, x2, y2 = (int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                crops.append(frame[y1:y2, x1:x2].copy())
                crop_sides.append(max(x2 - x1, y2 - y1))
            frame_crop_area = sum(crop.shape[0] * crop.shape[1] for crop in crops)
            total_crops += len(crops)
            total_crop_area += frame_crop_area
            maximum_frame_crop_area = max(maximum_frame_crop_area, frame_crop_area)

            results = []
            for start in range(0, len(crops), args.model_batch):
                results.extend(
                    model.predict(
                        source=crops[start : start + args.model_batch],
                        device=args.device,
                        imgsz=args.imgsz,
                        conf=inference_conf,
                        iou=args.iou,
                        classes=class_ids,
                        verbose=False,
                    )
                )

            accepted_raw = []
            raw_count = 0
            rejected_count = 0
            for roi_index, (roi_row, result) in enumerate(zip(roi_rows, results), start=1):
                model_times_ms.append(
                    sum(
                        float(result.speed.get(key, 0.0))
                        for key in ("preprocess", "inference", "postprocess")
                    )
                )
                boxes = result.boxes
                confidences = (
                    boxes.conf.detach().cpu().tolist() if boxes is not None else []
                )
                coordinates = (
                    boxes.xyxy.detach().cpu().tolist() if boxes is not None else []
                )
                offset_x = int(roi_row["x1"])
                offset_y = int(roi_row["y1"])
                is_watch_roi = roi_row["source"] == "watch"
                for confidence, xyxy in zip(confidences, coordinates):
                    raw_count += 1
                    raw_global_xyxy = [
                        float(xyxy[0] + offset_x),
                        float(xyxy[1] + offset_y),
                        float(xyxy[2] + offset_x),
                        float(xyxy[3] + offset_y),
                    ]
                    (
                        global_xyxy,
                        near_negative_endpoint,
                        negative_endpoint_distance,
                        negative_bounds,
                    ) = align_box_to_negative_events(
                        raw_global_xyxy,
                        roi_row,
                        metadata["width"],
                        metadata["height"],
                    )
                    assessment = assess_event_consistency(
                        global_xyxy,
                        positive_integral,
                        negative_integral,
                        expand_ratio=0.30,
                        min_margin=8,
                        max_margin=48,
                        min_polarity_pixels=4,
                        min_polarity_density=0.0001,
                        min_bbox_event_pixels=4,
                        min_bbox_event_density=0.002,
                        min_polarity_balance=0.01,
                    )
                    # WATCH can bridge a pairing gap, but it may no longer
                    # accept a high-confidence box with no current event at
                    # all.  A single current polarity is sufficient only for
                    # this short temporal bridge.
                    watch_override = (
                        is_watch_roi
                        and float(confidence) >= args.watch_min_conf
                        and assessment.bbox_event_pixels
                        >= assessment.required_bbox_event_pixels
                        and max(
                            assessment.support_positive_pixels,
                            assessment.support_negative_pixels,
                        )
                        >= 4
                        and near_negative_endpoint
                    )
                    accepted = (
                        assessment.passed and near_negative_endpoint
                    ) or watch_override
                    support_type = (
                        "event_aligned"
                        if assessment.passed and near_negative_endpoint
                        else "watch_event_bridge"
                    )
                    if not accepted:
                        rejected_count += 1
                    audit_rows.append(
                        {
                            "frame_index": frame_index,
                            "timestamp_seconds": frame_index / metadata["fps"],
                            "confidence": float(confidence),
                            "raw_x1": raw_global_xyxy[0],
                            "raw_y1": raw_global_xyxy[1],
                            "raw_x2": raw_global_xyxy[2],
                            "raw_y2": raw_global_xyxy[3],
                            "refined_x1": global_xyxy[0],
                            "refined_y1": global_xyxy[1],
                            "refined_x2": global_xyxy[2],
                            "refined_y2": global_xyxy[3],
                            "roi_index": roi_index,
                            "source_roi_index": roi_row["source_roi_index"],
                            "inference_view": roi_row["inference_view"],
                            "roi_source": roi_row["source"],
                            "track_id": roi_row["track_id"],
                            "watch_age": roi_row["watch_age"],
                            "event_consistent": assessment.passed,
                            "watch_override": watch_override,
                            "accepted": accepted,
                            "support_type": support_type if accepted else "rejected",
                            "event_filter_reason": assessment.reason,
                            "near_negative_endpoint": near_negative_endpoint,
                            "negative_endpoint_distance": negative_endpoint_distance,
                            "negative_x1": (
                                negative_bounds[0] if negative_bounds else -1
                            ),
                            "negative_y1": (
                                negative_bounds[1] if negative_bounds else -1
                            ),
                            "negative_x2": (
                                negative_bounds[2] if negative_bounds else -1
                            ),
                            "negative_y2": (
                                negative_bounds[3] if negative_bounds else -1
                            ),
                            "negative_hard_contained": (
                                negative_bounds is None
                                or (
                                    global_xyxy[0] <= negative_bounds[0]
                                    and global_xyxy[1] <= negative_bounds[1]
                                    and global_xyxy[2] >= negative_bounds[2]
                                    and global_xyxy[3] >= negative_bounds[3]
                                )
                            ),
                            "bbox_event_pixels": assessment.bbox_event_pixels,
                            "bbox_event_density": assessment.bbox_event_density,
                            "support_positive_pixels": assessment.support_positive_pixels,
                            "support_negative_pixels": assessment.support_negative_pixels,
                        }
                    )
                    if accepted:
                        accepted_raw.append(
                            {
                                "confidence": float(confidence),
                                "xyxy": global_xyxy,
                                "raw_xyxy": raw_global_xyxy,
                                "negative_bounds": negative_bounds,
                                "support_type": support_type,
                                "roi_index": roi_index,
                                "source_roi_index": int(roi_row["source_roi_index"]),
                                "inference_view": roi_row["inference_view"],
                                "track_id": int(roi_row["track_id"]),
                                "watch_age": int(roi_row["watch_age"]),
                            }
                        )

            detections = global_nms(accepted_raw, args.global_iou)
            for detection in detections:
                detection_rows.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_index / metadata["fps"],
                        "confidence": detection["confidence"],
                        "x1": detection["xyxy"][0],
                        "y1": detection["xyxy"][1],
                        "x2": detection["xyxy"][2],
                        "y2": detection["xyxy"][3],
                        "raw_x1": detection["raw_xyxy"][0],
                        "raw_y1": detection["raw_xyxy"][1],
                        "raw_x2": detection["raw_xyxy"][2],
                        "raw_y2": detection["raw_xyxy"][3],
                        "support_type": detection["support_type"],
                        "source_roi_index": detection["roi_index"],
                        "source_event_roi_index": detection["source_roi_index"],
                        "inference_view": detection["inference_view"],
                        "track_id": detection["track_id"],
                        "watch_age": detection["watch_age"],
                        "negative_x1": (
                            detection["negative_bounds"][0]
                            if detection["negative_bounds"]
                            else -1
                        ),
                        "negative_y1": (
                            detection["negative_bounds"][1]
                            if detection["negative_bounds"]
                            else -1
                        ),
                        "negative_x2": (
                            detection["negative_bounds"][2]
                            if detection["negative_bounds"]
                            else -1
                        ),
                        "negative_y2": (
                            detection["negative_bounds"][3]
                            if detection["negative_bounds"]
                            else -1
                        ),
                        "negative_hard_contained": (
                            detection["negative_bounds"] is None
                            or (
                                detection["xyxy"][0]
                                <= detection["negative_bounds"][0]
                                and detection["xyxy"][1]
                                <= detection["negative_bounds"][1]
                                and detection["xyxy"][2]
                                >= detection["negative_bounds"][2]
                                and detection["xyxy"][3]
                                >= detection["negative_bounds"][3]
                            )
                        ),
                    }
                )

            event_overlay = np.zeros_like(frame)
            event_overlay[positive > 0] = (0, 0, 255)
            event_overlay[negative > 0] = (255, 0, 0)
            base = cv2.addWeighted(frame, 1.0, event_overlay, 0.44, 0)
            for roi_row in roi_rows:
                if not roi_row["draw_roi"]:
                    continue
                is_watch = roi_row["source"] == "watch"
                color = (255, 0, 255) if is_watch else (0, 255, 255)
                x1, y1, x2, y2 = (int(roi_row[key]) for key in ("x1", "y1", "x2", "y2"))
                cv2.rectangle(base, (x1, y1), (x2, y2), color, 4)

            frame_row = {
                "frame_index": frame_index,
                "timestamp_seconds": frame_index / metadata["fps"],
                "roi_count": len(source_roi_rows),
                "inference_view_count": len(roi_rows),
                "watch_roi_count": sum(
                    row["source"] == "watch" for row in source_roi_rows
                ),
                "raw_yolo_detections": raw_count,
                "rejected_by_support": rejected_count,
                "accepted_after_global_nms": len(detections),
            }
            for threshold in thresholds:
                kept = [
                    detection
                    for detection in detections
                    if detection["confidence"] >= threshold
                ]
                annotated = base.copy()
                for detection in kept:
                    draw_detection(annotated, detection)
                    stats[threshold]["confidences"].append(detection["confidence"])
                item = stats[threshold]
                item["detections"] += len(kept)
                item["event_supported_detections"] += sum(
                    detection["support_type"].startswith("event")
                    for detection in kept
                )
                item["watch_supported_detections"] += sum(
                    detection["support_type"].startswith("watch")
                    for detection in kept
                )
                item["frames_with_detections"] += int(bool(kept))
                frame_row[f"detections_conf_{threshold:.2f}".replace(".", "p")] = len(kept)
                cv2.rectangle(annotated, (16, 16), (1810, 86), (0, 0, 0), -1)
                cv2.putText(
                    annotated,
                    f"{model_label} | 3-frame PAIRED + WATCH | crop={crop_label} | conf={threshold:.2f} | "
                    f"frame {frame_index + 1}/{metadata['frame_count']} | "
                    f"ROIs={len(source_roi_rows)} views={len(roi_rows)} detections={len(kept)}",
                    (32, 63),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                writers[threshold].write(annotated)
            frame_rows.append(frame_row)

            frame_index += 1
            if frame_index % 50 == 0 or frame_index == metadata["frame_count"]:
                counts = ", ".join(
                    f"conf{threshold:.2f}={stats[threshold]['detections']}"
                    for threshold in thresholds
                )
                print(
                    f"processed {frame_index}/{metadata['frame_count']} | crops={total_crops} | {counts}",
                    flush=True,
                )
    finally:
        capture.release()
        for writer in writers.values():
            writer.release()

    elapsed = time.perf_counter() - started
    mean_model_time = statistics.fmean(model_times_ms) if model_times_ms else 0.0
    rows = []
    for threshold in thresholds:
        item = stats[threshold]
        confidences = item.pop("confidences")
        rows.append(
            {
                "confidence_threshold": threshold,
                **item,
                "mean_confidence": (
                    statistics.fmean(confidences) if confidences else 0.0
                ),
                "max_confidence": max(confidences, default=0.0),
            }
        )
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "video_metadata": metadata,
        "weights": str(weights),
        "model_label": model_label,
        "weights_sha256": file_sha256(weights),
        "parameter_count": parameter_count,
        "device": args.device,
        "imgsz": args.imgsz,
        "roi_variant": roi_variant,
        "roi_csv": str(roi_csv),
        "processed_frames": frame_index,
        "total_crops": total_crops,
        "average_crops_per_frame": total_crops / frame_index,
        "crop_mode": crop_label,
        "negative_endpoint_focus_size": args.negative_focus_size,
        "crop_size_range": [min(crop_sides, default=0), max(crop_sides, default=0)],
        "mean_crop_to_model_scale": (
            statistics.fmean(args.imgsz / side for side in crop_sides)
            if crop_sides
            else 0.0
        ),
        "average_crop_area_ratio": total_crop_area
        / frame_index
        / (metadata["width"] * metadata["height"]),
        "maximum_crop_area_ratio": maximum_frame_crop_area
        / (metadata["width"] * metadata["height"]),
        "watch_policy": {
            "maximum_watch_age_frames": 6,
            "watch_override_minimum_confidence": args.watch_min_conf,
            "watch_boxes_are_anchored_to_three_frame_tracks": True,
            "watch_detection_still_requires_current_event_pixels": True,
        },
        "event_consistency_policy": {
            "minimum_bbox_event_density": 0.002,
            "minimum_bbox_event_pixels": 4,
            "minimum_each_polarity_pixels_in_local_support": 4,
            "persistent_background_and_static_edge_suppression": True,
            "negative_endpoint_hard_containment": True,
            "maximum_negative_context_margin_pixels": 160,
        },
        "mean_model_time_ms_per_crop": mean_model_time,
        "model_fps_per_crop": 1000.0 / mean_model_time if mean_model_time else 0.0,
        "wall_seconds": elapsed,
        "results": rows,
        "method": (
            "YOLO receives only original-frame motion crops. Motion-compensated three-frame "
            "validation and polarity pairing provide normal event support. Exact dynamic ROI "
            "boxes keep the paired positive/negative event group together. A velocity-predicted "
            "watch crop may bridge up to six frames, but every accepted detection still "
            "requires current event pixels. Raw YOLO boxes are retained in the audit and "
            "the displayed box is expanded to hard-contain the tracked negative endpoint. "
            "Crops smaller than imgsz are enlarged by Ultralytics to improve tiny-target scale."
        ),
    }
    write_csv(output_dir / "frame_metrics.csv", frame_rows)
    write_csv(output_dir / "detection_support_audit.csv", audit_rows)
    write_csv(output_dir / "detections.csv", detection_rows)
    write_csv(output_dir / "threshold_summary.csv", rows)
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
