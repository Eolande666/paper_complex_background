#!/usr/bin/env python3
"""Run two YOLO models on several de-duplicated signed-event crops per frame."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from event_consistency import assess_event_consistency, event_integral
from event_roi_yolo_compare import (
    MODEL_SPECS,
    EventRoi,
    connected_components,
    draw_detection,
    draw_header,
    drone_class_ids,
    file_sha256,
    fixed_window,
    get_video_metadata,
    open_writer,
    overlay_events,
)
from main import SignedFrameDiffer


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "event_multi_roi_yolo_detection"
DEFAULT_MODEL_WEIGHTS = dict(MODEL_SPECS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--model-keys",
        nargs="+",
        choices=tuple(DEFAULT_MODEL_WEIGHTS),
        default=list(DEFAULT_MODEL_WEIGHTS),
    )
    parser.add_argument(
        "--ours-weights",
        type=Path,
        default=DEFAULT_MODEL_WEIGHTS["ours_yolov8n_poisson"],
    )
    parser.add_argument(
        "--online-weights",
        type=Path,
        default=DEFAULT_MODEL_WEIGHTS["online_yolov8_contrast"],
    )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--event-threshold", type=int, default=20)
    parser.add_argument("--blur-size", type=int, default=5)
    parser.add_argument("--component-min-area", type=int, default=20)
    parser.add_argument("--min-positive-pixels", type=int, default=100)
    parser.add_argument("--min-negative-pixels", type=int, default=100)
    parser.add_argument("--pair-distance", type=float, default=480.0)
    parser.add_argument("--crop-width", type=int, default=640)
    parser.add_argument("--crop-height", type=int, default=640)
    parser.add_argument("--max-rois", type=int, default=4)
    parser.add_argument("--roi-iou-threshold", type=float, default=0.25)
    parser.add_argument("--global-detection-iou", type=float, default=0.50)
    parser.add_argument("--model-batch", type=int, default=2)
    parser.add_argument("--event-expand-ratio", type=float, default=0.25)
    parser.add_argument("--event-min-margin", type=int, default=12)
    parser.add_argument("--event-max-margin", type=int, default=48)
    parser.add_argument("--min-detection-polarity-pixels", type=int, default=8)
    parser.add_argument("--min-detection-polarity-density", type=float, default=0.0002)
    parser.add_argument("--min-detection-event-pixels", type=int, default=8)
    parser.add_argument("--min-detection-event-density", type=float, default=0.01)
    parser.add_argument("--min-detection-polarity-balance", type=float, default=0.02)
    return parser.parse_args()


def rectangle_iou(a: tuple[int, int, int, int] | list[float], b: tuple[int, int, int, int] | list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(
        0.0, float(a[3]) - float(a[1])
    )
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(
        0.0, float(b[3]) - float(b[1])
    )
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def select_event_rois(
    positive_mask: np.ndarray,
    negative_mask: np.ndarray,
    crop_width: int,
    crop_height: int,
    component_min_area: int,
    min_positive_pixels: int,
    min_negative_pixels: int,
    pair_distance: float,
    previous_centers: list[tuple[float, float]],
    max_rois: int,
    roi_iou_threshold: float,
) -> list[EventRoi]:
    frame_height, frame_width = positive_mask.shape
    positive_components = connected_components(positive_mask, component_min_area, limit=96)
    negative_components = connected_components(negative_mask, component_min_area, limit=96)
    if not positive_components or not negative_components:
        return []

    candidates: dict[tuple[int, int, int, int], EventRoi] = {}
    for negative in negative_components:
        positive = min(
            positive_components,
            key=lambda item: math.hypot(
                item.center_x - negative.center_x,
                item.center_y - negative.center_y,
            ),
        )
        pair_distance_value = math.hypot(
            positive.center_x - negative.center_x,
            positive.center_y - negative.center_y,
        )
        if pair_distance_value > pair_distance:
            continue

        pair_area = positive.area + negative.area
        center_x = (
            positive.center_x * positive.area + negative.center_x * negative.area
        ) / pair_area
        center_y = (
            positive.center_y * positive.area + negative.center_y * negative.area
        ) / pair_area
        window = fixed_window(
            center_x,
            center_y,
            frame_width,
            frame_height,
            crop_width,
            crop_height,
        )
        x1, y1, x2, y2 = window
        positive_pixels = int(np.count_nonzero(positive_mask[y1:y2, x1:x2]))
        negative_pixels = int(np.count_nonzero(negative_mask[y1:y2, x1:x2]))
        if positive_pixels < min_positive_pixels or negative_pixels < min_negative_pixels:
            continue

        pair_balance = 2.0 * min(positive.area, negative.area) / pair_area
        roi_balance = 2.0 * min(positive_pixels, negative_pixels) / (
            positive_pixels + negative_pixels
        )
        score = pair_area * (0.5 + 0.5 * pair_balance)
        score += 0.15 * (positive_pixels + negative_pixels) * roi_balance
        if previous_centers:
            roi_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            nearest_previous = min(
                math.hypot(
                    roi_center[0] - previous[0],
                    roi_center[1] - previous[1],
                )
                for previous in previous_centers
            )
            score *= 1.0 + 0.50 * math.exp(-nearest_previous / 320.0)

        roi = EventRoi(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            positive_pixels=positive_pixels,
            negative_pixels=negative_pixels,
            score=score,
        )
        current = candidates.get(window)
        if current is None or roi.score > current.score:
            candidates[window] = roi

    selected: list[EventRoi] = []
    for candidate in sorted(candidates.values(), key=lambda item: item.score, reverse=True):
        candidate_box = (candidate.x1, candidate.y1, candidate.x2, candidate.y2)
        if any(
            rectangle_iou(
                candidate_box,
                (existing.x1, existing.y1, existing.x2, existing.y2),
            )
            > roi_iou_threshold
            for existing in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= max_rois:
            break
    return selected


def global_nms(detections: list[dict], iou_threshold: float) -> list[dict]:
    kept: list[dict] = []
    for detection in sorted(detections, key=lambda item: item["confidence"], reverse=True):
        if any(
            rectangle_iou(detection["xyxy"], existing["xyxy"]) > iou_threshold
            for existing in kept
        ):
            continue
        kept.append(detection)
    return kept


def make_crop_mosaic(
    crops: list[np.ndarray],
    positive_crops: list[np.ndarray],
    negative_crops: list[np.ndarray],
    rois: list[EventRoi],
) -> np.ndarray:
    mosaic = np.zeros((640, 640, 3), dtype=np.uint8)
    for index, (crop, positive, negative, roi) in enumerate(
        zip(crops, positive_crops, negative_crops, rois)
    ):
        preview = overlay_events(crop, positive, negative)
        preview = cv2.resize(preview, (320, 320), interpolation=cv2.INTER_AREA)
        row = index // 2
        column = index % 2
        x1 = column * 320
        y1 = row * 320
        mosaic[y1 : y1 + 320, x1 : x1 + 320] = preview
        cv2.rectangle(mosaic, (x1, y1), (x1 + 319, y1 + 319), (0, 255, 255), 3)
        cv2.putText(
            mosaic,
            f"ROI {index + 1} p={roi.positive_pixels} n={roi.negative_pixels}",
            (x1 + 10, y1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    if not crops:
        cv2.putText(
            mosaic,
            "no paired positive/negative event ROI",
            (55, 320),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return mosaic


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    if args.max_rois < 2:
        raise ValueError("This multi-ROI workflow requires --max-rois >= 2")

    metadata = get_video_metadata(video)
    requested_weights = {
        "ours_yolov8n_poisson": args.ours_weights.resolve(),
        "online_yolov8_contrast": args.online_weights.resolve(),
    }
    model_specs = [(key, requested_weights[key]) for key in args.model_keys]
    for _, weights in model_specs:
        if not weights.is_file():
            raise FileNotFoundError(f"Model weights not found: {weights}")
    frame_width = metadata["width"]
    frame_height = metadata["height"]
    original_area = frame_width * frame_height
    crop_area = args.crop_width * args.crop_height
    maximum_combined_area = crop_area * args.max_rois * len(model_specs)
    if maximum_combined_area >= original_area:
        raise ValueError(
            "Maximum ROI inputs across all selected models must remain smaller than one full frame"
        )

    model_entries = []
    for model_key, weights in model_specs:
        model = YOLO(str(weights))
        names = {int(key): str(value) for key, value in model.names.items()}
        model_entries.append(
            {
                "key": model_key,
                "weights": weights,
                "weights_sha256": file_sha256(weights),
                "model": model,
                "classes": drone_class_ids(names),
                "parameters": sum(parameter.numel() for parameter in model.model.parameters()),
                "writer": open_writer(
                    output_dir / f"{model_key}_multi_event_roi.mp4",
                    metadata["fps"],
                    (frame_width, frame_height),
                ),
                "detections": 0,
                "raw_yolo_detections": 0,
                "event_filter_rejections": 0,
                "frames_with_detections": 0,
                "confidences": [],
                "model_times_ms": [],
            }
        )

    mosaic_writer = open_writer(
        output_dir / "selected_multi_event_roi_mosaic.mp4",
        metadata["fps"],
        (640, 640),
    )
    capture = cv2.VideoCapture(str(video))
    differ = SignedFrameDiffer(
        threshold=args.event_threshold,
        blur_size=args.blur_size,
        min_area=args.component_min_area,
    )
    previous_centers: list[tuple[float, float]] = []
    no_roi_streak = 0
    frame_rows: list[dict] = []
    roi_rows: list[dict] = []
    detection_rows: list[dict] = []
    event_audit_rows: list[dict] = []
    frame_index = 0
    total_rois = 0
    frames_with_rois = 0
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            positive_mask, negative_mask, _ = differ.detect(frame)
            positive_integral = event_integral(positive_mask)
            negative_integral = event_integral(negative_mask)
            rois = select_event_rois(
                positive_mask=positive_mask,
                negative_mask=negative_mask,
                crop_width=args.crop_width,
                crop_height=args.crop_height,
                component_min_area=args.component_min_area,
                min_positive_pixels=args.min_positive_pixels,
                min_negative_pixels=args.min_negative_pixels,
                pair_distance=args.pair_distance,
                previous_centers=previous_centers,
                max_rois=args.max_rois,
                roi_iou_threshold=args.roi_iou_threshold,
            )
            if rois:
                previous_centers = [roi.center for roi in rois]
                no_roi_streak = 0
                frames_with_rois += 1
            else:
                no_roi_streak += 1
                if no_roi_streak >= 3:
                    previous_centers = []

            total_rois += len(rois)
            crops = [frame[roi.y1 : roi.y2, roi.x1 : roi.x2].copy() for roi in rois]
            positive_crops = [
                positive_mask[roi.y1 : roi.y2, roi.x1 : roi.x2] for roi in rois
            ]
            negative_crops = [
                negative_mask[roi.y1 : roi.y2, roi.x1 : roi.x2] for roi in rois
            ]
            mosaic_writer.write(
                make_crop_mosaic(crops, positive_crops, negative_crops, rois)
            )

            for roi_index, roi in enumerate(rois):
                roi_rows.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_index / metadata["fps"],
                        "roi_index": roi_index + 1,
                        "x1": roi.x1,
                        "y1": roi.y1,
                        "x2": roi.x2,
                        "y2": roi.y2,
                        "positive_event_pixels": roi.positive_pixels,
                        "negative_event_pixels": roi.negative_pixels,
                        "score": roi.score,
                        "crop_area_pixels": crop_area,
                    }
                )

            model_counts = {}
            for entry in model_entries:
                raw_detections: list[dict] = []
                if crops:
                    results = []
                    for start in range(0, len(crops), args.model_batch):
                        results.extend(
                            entry["model"].predict(
                                source=crops[start : start + args.model_batch],
                                device=args.device,
                                imgsz=args.imgsz,
                                conf=args.conf,
                                iou=args.iou,
                                classes=entry["classes"],
                                verbose=False,
                            )
                        )

                    for roi_index, (roi, result) in enumerate(zip(rois, results)):
                        entry["model_times_ms"].append(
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
                        for confidence, xyxy in zip(confidences, coordinates):
                            global_xyxy = [
                                float(xyxy[0] + roi.x1),
                                float(xyxy[1] + roi.y1),
                                float(xyxy[2] + roi.x1),
                                float(xyxy[3] + roi.y1),
                            ]
                            assessment = assess_event_consistency(
                                global_xyxy,
                                positive_integral,
                                negative_integral,
                                expand_ratio=args.event_expand_ratio,
                                min_margin=args.event_min_margin,
                                max_margin=args.event_max_margin,
                                min_polarity_pixels=args.min_detection_polarity_pixels,
                                min_polarity_density=args.min_detection_polarity_density,
                                min_bbox_event_pixels=args.min_detection_event_pixels,
                                min_bbox_event_density=args.min_detection_event_density,
                                min_polarity_balance=args.min_detection_polarity_balance,
                            )
                            assessment_dict = assessment.to_dict()
                            entry["raw_yolo_detections"] += 1
                            event_audit_rows.append(
                                {
                                    "model": entry["key"],
                                    "frame_index": frame_index,
                                    "timestamp_seconds": frame_index / metadata["fps"],
                                    "confidence": float(confidence),
                                    "x1": global_xyxy[0],
                                    "y1": global_xyxy[1],
                                    "x2": global_xyxy[2],
                                    "y2": global_xyxy[3],
                                    "source_roi_index": roi_index + 1,
                                    "event_consistent": assessment.passed,
                                    "event_filter_reason": assessment.reason,
                                    **{
                                        key: value
                                        for key, value in assessment_dict.items()
                                        if key not in {"passed", "reason"}
                                    },
                                }
                            )
                            if not assessment.passed:
                                entry["event_filter_rejections"] += 1
                                continue
                            raw_detections.append(
                                {
                                    "confidence": float(confidence),
                                    "xyxy": global_xyxy,
                                    "roi_index": roi_index + 1,
                                    "event_support": assessment_dict,
                                }
                            )

                detections = global_nms(raw_detections, args.global_detection_iou)
                model_counts[entry["key"]] = len(detections)
                entry["detections"] += len(detections)
                entry["frames_with_detections"] += int(bool(detections))
                entry["confidences"].extend(
                    detection["confidence"] for detection in detections
                )

                event_overlay = np.zeros_like(frame)
                annotated = frame.copy()
                for roi_index, (roi, positive_crop, negative_crop) in enumerate(
                    zip(rois, positive_crops, negative_crops)
                ):
                    event_view = event_overlay[roi.y1 : roi.y2, roi.x1 : roi.x2]
                    event_view[positive_crop > 0] = (0, 0, 255)
                    event_view[negative_crop > 0] = (255, 0, 0)
                    cv2.rectangle(
                        annotated,
                        (roi.x1, roi.y1),
                        (roi.x2, roi.y2),
                        (0, 255, 255),
                        5,
                    )
                    cv2.putText(
                        annotated,
                        f"ROI {roi_index + 1} p={roi.positive_pixels} n={roi.negative_pixels}",
                        (roi.x1, max(35, roi.y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.72,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                annotated = cv2.addWeighted(annotated, 1.0, event_overlay, 0.40, 0)

                for detection in detections:
                    xyxy = detection["xyxy"]
                    draw_detection(
                        annotated,
                        [xyxy[0], xyxy[1], xyxy[2], xyxy[3]],
                        detection["confidence"],
                        offset_x=0,
                        offset_y=0,
                    )
                    detection_rows.append(
                        {
                            "model": entry["key"],
                            "frame_index": frame_index,
                            "timestamp_seconds": frame_index / metadata["fps"],
                            "confidence": detection["confidence"],
                            "x1": xyxy[0],
                            "y1": xyxy[1],
                            "x2": xyxy[2],
                            "y2": xyxy[3],
                            "source_roi_index": detection["roi_index"],
                            "bbox_event_pixels": detection["event_support"][
                                "bbox_event_pixels"
                            ],
                            "bbox_event_density": detection["event_support"][
                                "bbox_event_density"
                            ],
                            "support_positive_pixels": detection["event_support"][
                                "support_positive_pixels"
                            ],
                            "support_negative_pixels": detection["event_support"][
                                "support_negative_pixels"
                            ],
                        }
                    )

                state = (
                    f"{len(rois)} event crops | event-confirmed detections={len(detections)} | "
                    f"crop area {len(rois) * crop_area / original_area:.1%}"
                    if rois
                    else "YOLO skipped: no paired positive/negative event ROI"
                )
                draw_header(
                    annotated,
                    f"{entry['key']} | frame {frame_index + 1}/{metadata['frame_count']} | {state}",
                )
                entry["writer"].write(annotated)

            frame_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / metadata["fps"],
                    "roi_count": len(rois),
                    "total_crop_area_pixels": len(rois) * crop_area,
                    "crop_area_ratio": len(rois) * crop_area / original_area,
                    "both_models_area_ratio": len(rois)
                    * crop_area
                    * len(model_specs)
                    / original_area,
                    "selected_model_count": len(model_specs),
                    **{
                        f"{model_key}_detections": count
                        for model_key, count in model_counts.items()
                    },
                }
            )

            frame_index += 1
            if frame_index % 50 == 0 or frame_index == metadata["frame_count"]:
                counts = ", ".join(
                    f"{entry['key']}={entry['detections']}" for entry in model_entries
                )
                print(
                    f"processed {frame_index}/{metadata['frame_count']}, "
                    f"total_rois={total_rois}, detections: {counts}",
                    flush=True,
                )
    finally:
        capture.release()
        mosaic_writer.release()
        for entry in model_entries:
            entry["writer"].release()

    elapsed = time.perf_counter() - started
    summaries = []
    for entry in model_entries:
        model_times = entry["model_times_ms"]
        mean_model_time = statistics.fmean(model_times) if model_times else 0.0
        summaries.append(
            {
                "model": entry["key"],
                "weights": str(entry["weights"].resolve()),
                "weights_sha256": entry["weights_sha256"],
                "parameter_count": entry["parameters"],
                "raw_yolo_detections": entry["raw_yolo_detections"],
                "rejected_by_event_consistency_before_nms": entry[
                    "event_filter_rejections"
                ],
                "detections_after_global_nms": entry["detections"],
                "frames_with_detections": entry["frames_with_detections"],
                "mean_confidence": statistics.fmean(entry["confidences"])
                if entry["confidences"]
                else 0.0,
                "max_confidence": max(entry["confidences"], default=0.0),
                "mean_model_time_ms_per_crop": mean_model_time,
                "model_fps_per_crop": 1000.0 / mean_model_time
                if mean_model_time
                else 0.0,
                "output_video": str(
                    (output_dir / f"{entry['key']}_multi_event_roi.mp4").resolve()
                ),
            }
        )

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "video_metadata": metadata,
        "roi_policy": {
            "maximum_rois_per_frame": args.max_rois,
            "crop_size": [args.crop_width, args.crop_height],
            "roi_iou_deduplication_threshold": args.roi_iou_threshold,
            "positive_and_negative_events_required": True,
            "minimum_positive_pixels": args.min_positive_pixels,
            "minimum_negative_pixels": args.min_negative_pixels,
            "crops_materialized_once_and_reused_by_both_models": True,
            "maximum_single_model_area_ratio": args.max_rois
            * crop_area
            / original_area,
            "maximum_both_models_area_ratio": maximum_combined_area / original_area,
            "selected_model_count": len(model_specs),
            "maximum_all_selected_models_area_ratio": maximum_combined_area
            / original_area,
            "global_detection_nms_iou": args.global_detection_iou,
        },
        "detection_event_policy": {
            "positive_and_negative_events_required_near_each_detection": True,
            "event_expand_ratio": args.event_expand_ratio,
            "event_min_margin": args.event_min_margin,
            "event_max_margin": args.event_max_margin,
            "minimum_polarity_pixels": args.min_detection_polarity_pixels,
            "minimum_polarity_density": args.min_detection_polarity_density,
            "minimum_bbox_event_pixels": args.min_detection_event_pixels,
            "minimum_bbox_event_density": args.min_detection_event_density,
            "minimum_polarity_balance": args.min_detection_polarity_balance,
            "applied_before_global_nms": True,
        },
        "processed_frames": frame_index,
        "frames_with_rois": frames_with_rois,
        "total_unique_rois": total_rois,
        "average_rois_per_frame": total_rois / frame_index if frame_index else 0.0,
        "wall_seconds": elapsed,
        "models": summaries,
        "crop_mosaic_video": str(
            (output_dir / "selected_multi_event_roi_mosaic.mp4").resolve()
        ),
    }
    write_csv(output_dir / "frame_summary.csv", frame_rows)
    write_csv(output_dir / "event_rois.csv", roi_rows)
    write_csv(output_dir / "detections.csv", detection_rows)
    write_csv(output_dir / "detection_event_consistency.csv", event_audit_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
