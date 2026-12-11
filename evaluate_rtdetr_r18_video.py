#!/usr/bin/env python3
"""Evaluate RT-DETR-R18 (public drone data) on the real transmission video.

Same evaluation protocol as evaluate_reviewed_video.py: identical three-frame
event ROI pipeline, identical event-consistency filtering, identical metrics
(AP from conf 0.001, fixed conf 0.25 report). Only the detector front-end is
replaced (official RT-DETR-R18 checkpoint via rtdetr_r18_detector.py, which
reproduces the ultralytics letterbox 640 preprocessing of the YOLO runs).

Modes: full (whole 4K frame -> letterbox 640) and event_roi (three-frame
event ROIs -> crops -> 640).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class

from detect_precomputed_motion_rois import (
    align_box_to_negative_events,
    global_nms,
    read_rois,
)
from event_consistency import assess_event_consistency, event_integral
from evaluate_reviewed_video import (
    FIXED_CONFIDENCE,
    GROUND_TRUTH,
    INFERENCE_CONFIDENCE,
    IOU_THRESHOLDS,
    MetricAccumulator,
    build_inference_views,
    load_ground_truth,
    synchronize_mps,
)
from event_roi_yolo_compare import get_video_metadata
from motion_event_variants import MotionCompensatedThreeFrameDiffer
from rtdetr_r18_detector import RTDETRR18Detector


PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
VIDEO = PROJECT / "input/recording_20260513_dianwangshipai.avi"
ROI_DIR = PROJECT / "output/final_results/roi_data"
ROI_CSV = ROI_DIR / "three_frame_paired_watch_rois.csv"
SUPPRESSION_MASK = ROI_DIR / "three_frame_suppression_mask.png"
OUTPUT = PROJECT / "output/final_results/metrics/reviewed_video_evaluation"
DEFAULT_CHECKPOINT = Path(
    "/Users/eolande/vscode_project/rtdetr_r18_drone_experiment/runs/rtdetr_r18_public_drone/checkpoints/best.pth"
)


def detections_to_array(detections: list[tuple[int, int, int, int, float, int]]) -> np.ndarray:
    if not detections:
        return np.zeros((0, 6), dtype=np.float32)
    return np.asarray(detections, dtype=np.float32)


def warm_up(detector: RTDETRR18Detector) -> None:
    detector.predict(np.zeros((640, 640, 3), dtype=np.uint8))
    detector.predict(np.zeros((640, 640, 3), dtype=np.uint8))
    synchronize_mps()


def evaluate_full(
    detector: RTDETRR18Detector, targets_by_frame: dict[int, np.ndarray]
) -> tuple[dict, MetricAccumulator]:
    metadata = get_video_metadata(VIDEO)
    capture = cv2.VideoCapture(str(VIDEO))
    accumulator = MetricAccumulator()
    processing_seconds = 0.0
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        synchronize_mps()
        started = time.perf_counter()
        detections = detector.predict(frame)
        synchronize_mps()
        processing_seconds += time.perf_counter() - started
        predictions = detections_to_array(detections)
        targets = targets_by_frame.get(frame_index, np.zeros((0, 5), np.float32))
        accumulator.add(frame_index, predictions, targets)
        frame_index += 1
        if frame_index % 100 == 0:
            print(f"full: {frame_index}/{metadata['frame_count']}", flush=True)
    capture.release()
    metrics = accumulator.summarize()
    metrics.update(
        {
            "mode": "full_original_rgb_frame",
            "processed_frames": frame_index,
            "processing_seconds_excluding_video_io": processing_seconds,
            "fps": frame_index / processing_seconds,
            "fps_definition": "source frames / MPS model inference and postprocess seconds; video decode and disk I/O excluded",
        }
    )
    return metrics, accumulator


def evaluate_event_roi(
    detector: RTDETRR18Detector, targets_by_frame: dict[int, np.ndarray]
) -> tuple[dict, MetricAccumulator]:
    metadata = get_video_metadata(VIDEO)
    rois_by_frame = read_rois(ROI_CSV)
    suppression = cv2.imread(str(SUPPRESSION_MASK), cv2.IMREAD_GRAYSCALE)
    if suppression is None:
        raise FileNotFoundError(SUPPRESSION_MASK)
    valid_motion = cv2.bitwise_not(suppression)
    differ = MotionCompensatedThreeFrameDiffer(
        threshold=12,
        blur_size=3,
        maximum_displacement=520.0,
    )
    capture = cv2.VideoCapture(str(VIDEO))
    accumulator = MetricAccumulator()
    processing_seconds = 0.0
    frame_index = 0
    crop_count = 0
    accepted_count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        synchronize_mps()
        started = time.perf_counter()
        positive, negative = differ.detect(frame)
        positive = cv2.bitwise_and(positive, valid_motion)
        negative = cv2.bitwise_and(negative, valid_motion)
        positive_integral = event_integral(positive)
        negative_integral = event_integral(negative)
        views = build_inference_views(
            rois_by_frame.get(frame_index, []),
            negative,
            metadata["width"],
            metadata["height"],
        )
        crops = [
            frame[int(row["y1"]) : int(row["y2"]), int(row["x1"]) : int(row["x2"])].copy()
            for row in views
        ]
        crop_count += len(crops)
        per_crop_detections = detector.predict_batch(crops)

        candidates = []
        for view_index, (view, detections) in enumerate(zip(views, per_crop_detections), start=1):
            offset_x, offset_y = int(view["x1"]), int(view["y1"])
            is_watch = view["source"] == "watch"
            for prediction in detections_to_array(detections):
                raw_box = [
                    float(prediction[0] + offset_x),
                    float(prediction[1] + offset_y),
                    float(prediction[2] + offset_x),
                    float(prediction[3] + offset_y),
                ]
                final_box, near_negative, _, negative_bounds = align_box_to_negative_events(
                    raw_box,
                    view,
                    metadata["width"],
                    metadata["height"],
                )
                assessment = assess_event_consistency(
                    final_box,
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
                watch_override = (
                    is_watch
                    and float(prediction[4]) >= 0.60
                    and assessment.bbox_event_pixels >= assessment.required_bbox_event_pixels
                    and max(
                        assessment.support_positive_pixels,
                        assessment.support_negative_pixels,
                    )
                    >= 4
                    and near_negative
                )
                if not ((assessment.passed and near_negative) or watch_override):
                    continue
                candidates.append(
                    {
                        "confidence": float(prediction[4]),
                        "xyxy": final_box,
                        "raw_xyxy": raw_box,
                        "negative_bounds": negative_bounds,
                        "support_type": "watch_event_bridge" if watch_override else "event_aligned",
                        "roi_index": view_index,
                        "source_roi_index": int(view["source_roi_index"]),
                        "inference_view": view["inference_view"],
                        "track_id": int(view["track_id"]),
                        "watch_age": int(view["watch_age"]),
                    }
                )
        detections = global_nms(candidates, 0.50)
        synchronize_mps()
        processing_seconds += time.perf_counter() - started
        accepted_count += len(detections)
        final_predictions = np.asarray(
            [d["xyxy"] + [d["confidence"], 0.0] for d in detections],
            dtype=np.float32,
        ).reshape(-1, 6)
        targets = targets_by_frame.get(frame_index, np.zeros((0, 5), np.float32))
        accumulator.add(frame_index, final_predictions, targets)
        frame_index += 1
        if frame_index % 100 == 0:
            print(f"event_roi: {frame_index}/{metadata['frame_count']}", flush=True)
    capture.release()
    metrics = accumulator.summarize()
    metrics.update(
        {
            "mode": "three_frame_motion_compensated_event_roi_on_original_rgb",
            "box_variant": "raw_rgb_yolo_box_event_validated_without_event_envelope_fusion",
            "processed_frames": frame_index,
            "crop_count": crop_count,
            "mean_crops_per_frame": crop_count / frame_index,
            "accepted_prediction_count": accepted_count,
            "processing_seconds_excluding_video_io": processing_seconds,
            "fps": frame_index / processing_seconds,
            "fps_definition": "source frames / (three-frame event extraction + crop preparation + MPS inference + event filtering and postprocess seconds); video decode and disk I/O excluded",
        }
    )
    return metrics, accumulator


def evaluate_model(name: str, weights: Path, modes: list[str], output: Path) -> None:
    weights = weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    targets_by_frame = load_ground_truth()
    detector = RTDETRR18Detector(str(weights))
    warm_up(detector)
    model_dir = output / name
    model_dir.mkdir(parents=True, exist_ok=True)
    combined_path = model_dir / "metrics.json"
    combined = (
        json.loads(combined_path.read_text()) if combined_path.exists() else {}
    )
    combined.update({
        "model": name,
        "weights": str(weights),
        "device": "mps",
        "imgsz": 640,
        "inference_confidence_for_ap": INFERENCE_CONFIDENCE,
        "fixed_confidence_report": FIXED_CONFIDENCE,
        "iou_thresholds": IOU_THRESHOLDS.tolist(),
        "ground_truth": str(GROUND_TRUTH),
        "ground_truth_frames": sum(len(v) > 0 for v in targets_by_frame.values()),
        "ground_truth_instances": sum(len(v) for v in targets_by_frame.values()),
    })
    for mode in modes:
        if mode == "full":
            metrics, accumulator = evaluate_full(detector, targets_by_frame)
        else:
            metrics, accumulator = evaluate_event_roi(detector, targets_by_frame)
        combined[mode] = metrics
        accumulator.write_predictions(model_dir / f"{mode}_predictions.csv")
        (model_dir / f"{mode}_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2)
        )
        print(json.dumps({name: {mode: metrics}}, ensure_ascii=False, indent=2), flush=True)
    combined_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_CHECKPOINT,
        help="RT-DETR-R18 checkpoint (best.pth by default)",
    )
    parser.add_argument("--name", default="rtdetr_r18_public_drone")
    parser.add_argument("--mode", choices=["all", "full", "event_roi"], default="all")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; refusing to evaluate on CPU")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    modes = ["full", "event_roi"] if args.mode == "all" else [args.mode]
    evaluate_model(args.name, args.weights, modes, output)


if __name__ == "__main__":
    main()
