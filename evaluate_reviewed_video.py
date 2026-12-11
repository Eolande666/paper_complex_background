#!/usr/bin/env python3
"""Evaluate full-frame and event-ROI YOLO pipelines on reviewed video labels."""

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
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from detect_precomputed_motion_rois import (
    align_box_to_negative_events,
    global_nms,
    read_rois,
)
from event_consistency import assess_event_consistency, event_integral
from event_roi_yolo_compare import drone_class_ids, get_video_metadata
from motion_event_variants import MotionCompensatedThreeFrameDiffer


PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
VIDEO = PROJECT / "input/recording_20260513_dianwangshipai.avi"
GROUND_TRUTH = PROJECT / "annotations/original_video_ground_truth/annotations.csv"
ROI_DIR = PROJECT / "output/final_results/roi_data"
ROI_CSV = ROI_DIR / "three_frame_paired_watch_rois.csv"
SUPPRESSION_MASK = ROI_DIR / "three_frame_suppression_mask.png"
OUTPUT = PROJECT / "output/final_results/metrics/reviewed_video_evaluation"

MODELS = {
    "cecm_yolov8n_epoch40": Path(
        "/Users/eolande/vscode_project/poisson_image_editing/training_runs/"
        "yolov8n_drone_mps_8800/weights/epoch40.pt"
    ),
    "uav_yolov8x_online": PROJECT / "yolov8_best_contrast.pt",
}

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)
INFERENCE_CONFIDENCE = 0.001
FIXED_CONFIDENCE = 0.25


def synchronize_mps() -> None:
    if hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def load_ground_truth() -> dict[int, np.ndarray]:
    targets: dict[int, list[list[float]]] = defaultdict(list)
    with GROUND_TRUTH.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["needs_review"].strip().lower() in {"1", "true", "yes"}:
                raise RuntimeError(f"frame {row['frame_index']} is still pending review")
            targets[int(row["frame_index"])].append(
                [
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row["x2"]),
                    float(row["y2"]),
                    0.0,
                ]
            )
    return {
        frame_index: np.asarray(boxes, dtype=np.float32).reshape(-1, 5)
        for frame_index, boxes in targets.items()
    }


def box_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    if not len(first) or not len(second):
        return np.zeros((len(first), len(second)), dtype=np.float32)
    upper_left = np.maximum(first[:, None, :2], second[None, :, :2])
    lower_right = np.minimum(first[:, None, 2:], second[None, :, 2:])
    size = np.clip(lower_right - upper_left, 0, None)
    intersection = size[..., 0] * size[..., 1]
    first_area = np.clip(first[:, 2] - first[:, 0], 0, None) * np.clip(
        first[:, 3] - first[:, 1], 0, None
    )
    second_area = np.clip(second[:, 2] - second[:, 0], 0, None) * np.clip(
        second[:, 3] - second[:, 1], 0, None
    )
    return intersection / (
        first_area[:, None] + second_area[None, :] - intersection + 1e-9
    )


def match_predictions(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    correct = np.zeros((len(predictions), len(IOU_THRESHOLDS)), dtype=bool)
    if not len(predictions) or not len(targets):
        return correct
    overlaps = box_iou(targets[:, :4], predictions[:, :4])
    class_match = targets[:, 4:5] == predictions[None, :, 5]
    for column, threshold in enumerate(IOU_THRESHOLDS):
        target_index, prediction_index = np.nonzero(
            (overlaps >= threshold) & class_match
        )
        if not len(target_index):
            continue
        matches = np.column_stack(
            (
                target_index,
                prediction_index,
                overlaps[target_index, prediction_index],
            )
        )
        matches = matches[np.argsort(-matches[:, 2])]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[np.argsort(-matches[:, 2])]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        correct[matches[:, 1].astype(int), column] = True
    return correct


class MetricAccumulator:
    def __init__(self) -> None:
        self.tp: list[np.ndarray] = []
        self.conf: list[np.ndarray] = []
        self.pred_cls: list[np.ndarray] = []
        self.target_cls: list[np.ndarray] = []
        self.prediction_rows: list[dict] = []

    def add(self, frame_index: int, predictions: np.ndarray, targets: np.ndarray) -> None:
        self.tp.append(match_predictions(predictions, targets))
        self.conf.append(predictions[:, 4])
        self.pred_cls.append(predictions[:, 5])
        self.target_cls.append(targets[:, 4])
        for prediction in predictions:
            self.prediction_rows.append(
                {
                    "frame_index": frame_index,
                    "x1": float(prediction[0]),
                    "y1": float(prediction[1]),
                    "x2": float(prediction[2]),
                    "y2": float(prediction[3]),
                    "confidence": float(prediction[4]),
                    "class_id": int(prediction[5]),
                }
            )

    def summarize(self) -> dict:
        tp = np.concatenate(self.tp, axis=0)
        confidence = np.concatenate(self.conf, axis=0)
        pred_cls = np.concatenate(self.pred_cls, axis=0)
        target_cls = np.concatenate(self.target_cls, axis=0)
        stats = ap_per_class(
            tp,
            confidence,
            pred_cls,
            target_cls,
            names={0: "drone"},
        )
        precision, recall, ap = stats[2], stats[3], stats[5]

        selected = confidence >= FIXED_CONFIDENCE
        fixed_tp = int(tp[selected, 0].sum())
        fixed_fp = int(selected.sum()) - fixed_tp
        fixed_fn = int(len(target_cls)) - fixed_tp
        return {
            "precision": float(precision.mean()),
            "recall": float(recall.mean()),
            "mAP50": float(ap[:, 0].mean()),
            "mAP50-95": float(ap.mean()),
            "prediction_count_at_conf_0p001": int(len(confidence)),
            "fixed_confidence_0p25": {
                "true_positives_at_iou_0p5": fixed_tp,
                "false_positives_at_iou_0p5": fixed_fp,
                "false_negatives_at_iou_0p5": fixed_fn,
                "precision": fixed_tp / max(1, fixed_tp + fixed_fp),
                "recall": fixed_tp / max(1, fixed_tp + fixed_fn),
            },
        }

    def write_predictions(self, path: Path) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            fields = ["frame_index", "x1", "y1", "x2", "y2", "confidence", "class_id"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.prediction_rows)


def result_array(result) -> np.ndarray:
    boxes = result.boxes
    if boxes is None or not len(boxes):
        return np.zeros((0, 6), dtype=np.float32)
    return np.column_stack(
        (
            boxes.xyxy.detach().cpu().numpy(),
            boxes.conf.detach().cpu().numpy(),
            boxes.cls.detach().cpu().numpy(),
        )
    ).astype(np.float32)


def warm_up(model: YOLO, class_ids: list[int]) -> None:
    model.predict(
        [np.zeros((640, 640, 3), dtype=np.uint8)] * 2,
        device="mps",
        imgsz=640,
        conf=INFERENCE_CONFIDENCE,
        iou=0.45,
        classes=class_ids,
        verbose=False,
    )
    synchronize_mps()


def evaluate_full(model: YOLO, class_ids: list[int], targets_by_frame: dict[int, np.ndarray]) -> tuple[dict, MetricAccumulator]:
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
        result = model.predict(
            frame,
            device="mps",
            imgsz=640,
            conf=INFERENCE_CONFIDENCE,
            iou=0.45,
            classes=class_ids,
            max_det=300,
            verbose=False,
        )[0]
        synchronize_mps()
        processing_seconds += time.perf_counter() - started
        predictions = result_array(result)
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


def build_inference_views(
    source_rows: list[dict], negative: np.ndarray, width: int, height: int
) -> list[dict]:
    views = []
    for source_index, source in enumerate(source_rows, start=1):
        x1 = max(0, min(width, int(source["x1"])))
        y1 = max(0, min(height, int(source["y1"])))
        x2 = max(x1 + 1, min(width, int(source["x2"])))
        y2 = max(y1 + 1, min(height, int(source["y2"])))
        views.append(
            {
                **source,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "source_roi_index": source_index,
                "inference_view": "full_event_envelope",
            }
        )
        focus_size = 384
        if (
            source["source"] != "watch"
            and x2 - x1 >= focus_size
            and y2 - y1 >= focus_size
            and (x2 - x1 > focus_size or y2 - y1 > focus_size)
        ):
            local_negative = negative[y1:y2, x1:x2]
            negative_y, negative_x = np.nonzero(local_negative)
            if len(negative_x):
                center_x = x1 + float(np.mean(negative_x))
                center_y = y1 + float(np.mean(negative_y))
                fx1 = min(max(round(center_x - focus_size / 2), x1), x2 - focus_size)
                fy1 = min(max(round(center_y - focus_size / 2), y1), y2 - focus_size)
                views.append(
                    {
                        **source,
                        "x1": int(fx1),
                        "y1": int(fy1),
                        "x2": int(fx1 + focus_size),
                        "y2": int(fy1 + focus_size),
                        "source_roi_index": source_index,
                        "inference_view": "negative_endpoint_focus",
                    }
                )
    return views


def evaluate_event_roi(model: YOLO, class_ids: list[int], targets_by_frame: dict[int, np.ndarray]) -> tuple[dict, MetricAccumulator]:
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
    raw_accumulator = MetricAccumulator()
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
        results = []
        for offset in range(0, len(crops), 2):
            results.extend(
                model.predict(
                    crops[offset : offset + 2],
                    device="mps",
                    imgsz=640,
                    conf=INFERENCE_CONFIDENCE,
                    iou=0.45,
                    classes=class_ids,
                    max_det=300,
                    verbose=False,
                )
            )

        candidates = []
        for view_index, (view, result) in enumerate(zip(views, results), start=1):
            offset_x, offset_y = int(view["x1"]), int(view["y1"])
            is_watch = view["source"] == "watch"
            for prediction in result_array(result):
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
        raw_predictions = np.asarray(
            [d["raw_xyxy"] + [d["confidence"], 0.0] for d in detections],
            dtype=np.float32,
        ).reshape(-1, 6)
        targets = targets_by_frame.get(frame_index, np.zeros((0, 5), np.float32))
        accumulator.add(frame_index, final_predictions, targets)
        raw_accumulator.add(frame_index, raw_predictions, targets)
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
            "raw_yolo_box_metrics_after_same_event_filter": raw_accumulator.summarize(),
        }
    )
    return metrics, accumulator


def evaluate_model(name: str, weights: Path, modes: list[str], output: Path) -> None:
    weights = weights.resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    targets_by_frame = load_ground_truth()
    model = YOLO(str(weights))
    names = {int(key): str(value) for key, value in model.names.items()}
    class_ids = drone_class_ids(names)
    warm_up(model, class_ids)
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
            metrics, accumulator = evaluate_full(model, class_ids, targets_by_frame)
        else:
            metrics, accumulator = evaluate_event_roi(model, class_ids, targets_by_frame)
        combined[mode] = metrics
        accumulator.write_predictions(model_dir / f"{mode}_predictions.csv")
        (model_dir / f"{mode}_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2)
        )
        print(json.dumps({name: {mode: metrics}}, ensure_ascii=False, indent=2), flush=True)
    combined_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--mode", choices=["all", "full", "event_roi"], default="all")
    parser.add_argument(
        "--weights",
        type=Path,
        help="Evaluate a custom checkpoint instead of one of the built-in models.",
    )
    parser.add_argument(
        "--name",
        help="Output name for --weights; defaults to the checkpoint stem.",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; refusing to evaluate on CPU")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.weights is not None:
        if args.model != "all":
            raise ValueError("Do not combine --weights with --model.")
        selected_models = {args.name or args.weights.stem: args.weights}
    else:
        selected_models = (
            MODELS if args.model == "all" else {args.model: MODELS[args.model]}
        )
    modes = ["full", "event_roi"] if args.mode == "all" else [args.mode]
    for name, weights in selected_models.items():
        evaluate_model(name, weights, modes, output)


if __name__ == "__main__":
    main()
