#!/usr/bin/env python3
"""Select one signed-event ROI per frame and run two YOLO drone models on it."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "event_roi_yolo_detection"
MODEL_SPECS = (
    (
        "ours_yolov8n_poisson",
        Path(
            "/Users/eolande/vscode_project/poisson_image_editing/training_runs/"
            "yolov8n_drone_mps_8800/weights/best.pt"
        ),
    ),
    ("online_yolov8_contrast", PROJECT_DIR / "yolov8_best_contrast.pt"),
)


@dataclass(frozen=True)
class Component:
    x: int
    y: int
    width: int
    height: int
    area: int
    center_x: float
    center_y: float


@dataclass(frozen=True)
class EventRoi:
    x1: int
    y1: int
    x2: int
    y2: int
    positive_pixels: int
    negative_pixels: int
    score: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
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
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_video_metadata(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open input video: {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    metadata = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": fps,
        "frame_count": frame_count,
        "duration_seconds": frame_count / fps if fps else None,
    }
    capture.release()
    return metadata


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {path}")
    return writer


def connected_components(mask: np.ndarray, min_area: int, limit: int = 64) -> list[Component]:
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for index in range(1, count):
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        components.append(
            Component(
                x=int(stats[index, cv2.CC_STAT_LEFT]),
                y=int(stats[index, cv2.CC_STAT_TOP]),
                width=int(stats[index, cv2.CC_STAT_WIDTH]),
                height=int(stats[index, cv2.CC_STAT_HEIGHT]),
                area=area,
                center_x=float(centroids[index, 0]),
                center_y=float(centroids[index, 1]),
            )
        )
    return sorted(components, key=lambda item: item.area, reverse=True)[:limit]


def fixed_window(
    center_x: float,
    center_y: float,
    frame_width: int,
    frame_height: int,
    crop_width: int,
    crop_height: int,
) -> tuple[int, int, int, int]:
    x1 = int(round(center_x - crop_width / 2))
    y1 = int(round(center_y - crop_height / 2))
    x1 = min(max(x1, 0), frame_width - crop_width)
    y1 = min(max(y1, 0), frame_height - crop_height)
    return x1, y1, x1 + crop_width, y1 + crop_height


def select_event_roi(
    positive_mask: np.ndarray,
    negative_mask: np.ndarray,
    crop_width: int,
    crop_height: int,
    component_min_area: int,
    min_positive_pixels: int,
    min_negative_pixels: int,
    pair_distance: float,
    previous_center: tuple[float, float] | None,
) -> EventRoi | None:
    frame_height, frame_width = positive_mask.shape
    positive_components = connected_components(positive_mask, component_min_area)
    negative_components = connected_components(negative_mask, component_min_area)
    if not positive_components or not negative_components:
        return None

    candidates: dict[tuple[int, int, int, int], EventRoi] = {}
    for negative in negative_components:
        positive = min(
            positive_components,
            key=lambda item: math.hypot(
                item.center_x - negative.center_x,
                item.center_y - negative.center_y,
            ),
        )
        distance = math.hypot(
            positive.center_x - negative.center_x,
            positive.center_y - negative.center_y,
        )
        if distance > pair_distance:
            continue

        combined_area = positive.area + negative.area
        center_x = (
            positive.center_x * positive.area + negative.center_x * negative.area
        ) / combined_area
        center_y = (
            positive.center_y * positive.area + negative.center_y * negative.area
        ) / combined_area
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

        balance = 2.0 * min(positive_pixels, negative_pixels) / (
            positive_pixels + negative_pixels
        )
        score = (positive_pixels + negative_pixels) * (0.5 + 0.5 * balance)
        if previous_center is not None:
            roi_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            center_distance = math.hypot(
                roi_center[0] - previous_center[0],
                roi_center[1] - previous_center[1],
            )
            score *= 1.0 + 0.75 * math.exp(-center_distance / 320.0)

        roi = EventRoi(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            positive_pixels=positive_pixels,
            negative_pixels=negative_pixels,
            score=score,
        )
        existing = candidates.get(window)
        if existing is None or roi.score > existing.score:
            candidates[window] = roi

    return max(candidates.values(), key=lambda item: item.score, default=None)


def drone_class_ids(names: dict[int, str]) -> list[int]:
    accepted = {"drone", "uav", "unmanned aerial vehicle", "无人机"}
    ids = [class_id for class_id, name in names.items() if name.lower() in accepted]
    if not ids:
        raise RuntimeError(f"No drone class found in model names: {names}")
    return ids


def overlay_events(frame: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    overlay = np.zeros_like(frame)
    overlay[positive > 0] = (0, 0, 255)
    overlay[negative > 0] = (255, 0, 0)
    return cv2.addWeighted(frame, 1.0, overlay, 0.40, 0)


def draw_header(frame: np.ndarray, text: str) -> None:
    cv2.rectangle(frame, (16, 16), (1150, 84), (0, 0, 0), -1)
    cv2.putText(
        frame,
        text,
        (32, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_detection(
    frame: np.ndarray,
    xyxy: list[float],
    confidence: float,
    offset_x: int,
    offset_y: int,
) -> list[float]:
    local_x1, local_y1, local_x2, local_y2 = xyxy
    x1 = int(round(local_x1 + offset_x))
    y1 = int(round(local_y1 + offset_y))
    x2 = int(round(local_x2 + offset_x))
    y2 = int(round(local_y2 + offset_y))
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
    label = f"drone {confidence:.2f}"
    cv2.putText(
        frame,
        label,
        (x1, max(30, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return [float(x1), float(y1), float(x2), float(y2)]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    # Keep the legacy differ dependency local to this standalone entry point.
    # Other evaluators import this module only for shared metadata/model helpers;
    # importing a removed legacy differ at module load time broke those callers.
    from main import SignedFrameDiffer

    args = parse_args()
    video = args.video.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")

    metadata = get_video_metadata(video)
    frame_width = metadata["width"]
    frame_height = metadata["height"]
    original_area = frame_width * frame_height
    crop_area = args.crop_width * args.crop_height
    if args.crop_width > frame_width or args.crop_height > frame_height:
        raise ValueError("Crop dimensions exceed the source frame")
    if crop_area * len(MODEL_SPECS) >= original_area:
        raise ValueError("Combined crop inputs must remain smaller than one full frame")

    model_entries = []
    for model_key, weights in MODEL_SPECS:
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model = YOLO(str(weights))
        names = {int(key): str(value) for key, value in model.names.items()}
        model_entries.append(
            {
                "key": model_key,
                "weights": weights,
                "weights_sha256": file_sha256(weights),
                "model": model,
                "classes": drone_class_ids(names),
                "parameters": sum(p.numel() for p in model.model.parameters()),
                "writer": open_writer(
                    output_dir / f"{model_key}_event_roi.mp4",
                    metadata["fps"],
                    (frame_width, frame_height),
                ),
                "detections": 0,
                "frames_with_detections": 0,
                "confidences": [],
                "model_times_ms": [],
            }
        )

    crop_writer = open_writer(
        output_dir / "selected_event_roi_crops.mp4",
        metadata["fps"],
        (args.crop_width, args.crop_height),
    )
    capture = cv2.VideoCapture(str(video))
    differ = SignedFrameDiffer(
        threshold=args.event_threshold,
        blur_size=args.blur_size,
        min_area=args.component_min_area,
    )
    previous_center: tuple[float, float] | None = None
    missed_roi_frames = 0
    selected_frames = 0
    roi_rows: list[dict] = []
    detection_rows: list[dict] = []
    started = time.perf_counter()
    frame_index = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            positive_mask, negative_mask, _ = differ.detect(frame)
            roi = select_event_roi(
                positive_mask=positive_mask,
                negative_mask=negative_mask,
                crop_width=args.crop_width,
                crop_height=args.crop_height,
                component_min_area=args.component_min_area,
                min_positive_pixels=args.min_positive_pixels,
                min_negative_pixels=args.min_negative_pixels,
                pair_distance=args.pair_distance,
                previous_center=previous_center,
            )

            if roi is None:
                missed_roi_frames += 1
                if missed_roi_frames >= 3:
                    previous_center = None
                crop_preview = np.zeros(
                    (args.crop_height, args.crop_width, 3), dtype=np.uint8
                )
                cv2.putText(
                    crop_preview,
                    "no paired positive/negative event ROI",
                    (22, args.crop_height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                model_counts = {entry["key"]: 0 for entry in model_entries}
                for entry in model_entries:
                    annotated = frame.copy()
                    draw_header(
                        annotated,
                        f"{entry['key']} | frame {frame_index + 1}/{metadata['frame_count']} | YOLO skipped",
                    )
                    entry["writer"].write(annotated)
            else:
                selected_frames += 1
                missed_roi_frames = 0
                previous_center = roi.center
                x1, y1, x2, y2 = roi.x1, roi.y1, roi.x2, roi.y2

                # Exactly one crop is materialized and reused by both models.
                crop = frame[y1:y2, x1:x2].copy()
                positive_crop = positive_mask[y1:y2, x1:x2]
                negative_crop = negative_mask[y1:y2, x1:x2]
                crop_preview = overlay_events(crop, positive_crop, negative_crop)
                cv2.rectangle(
                    crop_preview,
                    (0, 0),
                    (args.crop_width - 1, args.crop_height - 1),
                    (0, 255, 255),
                    3,
                )
                cv2.putText(
                    crop_preview,
                    f"positive(red)={roi.positive_pixels} negative(blue)={roi.negative_pixels}",
                    (18, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

                model_counts = {}
                for entry in model_entries:
                    result = entry["model"].predict(
                        source=crop,
                        device=args.device,
                        imgsz=args.imgsz,
                        conf=args.conf,
                        iou=args.iou,
                        classes=entry["classes"],
                        verbose=False,
                    )[0]
                    boxes = result.boxes
                    confidences = (
                        boxes.conf.detach().cpu().tolist() if boxes is not None else []
                    )
                    coordinates = (
                        boxes.xyxy.detach().cpu().tolist() if boxes is not None else []
                    )
                    model_counts[entry["key"]] = len(confidences)
                    entry["detections"] += len(confidences)
                    entry["frames_with_detections"] += int(bool(confidences))
                    entry["confidences"].extend(float(value) for value in confidences)
                    model_time_ms = sum(
                        float(result.speed.get(key, 0.0))
                        for key in ("preprocess", "inference", "postprocess")
                    )
                    entry["model_times_ms"].append(model_time_ms)

                    event_overlay = np.zeros_like(frame)
                    event_overlay[y1:y2, x1:x2][positive_crop > 0] = (0, 0, 255)
                    event_overlay[y1:y2, x1:x2][negative_crop > 0] = (255, 0, 0)
                    annotated = cv2.addWeighted(frame, 1.0, event_overlay, 0.40, 0)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 5)
                    cv2.putText(
                        annotated,
                        f"event ROI | pos={roi.positive_pixels} neg={roi.negative_pixels}",
                        (x1, max(35, y1 - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.85,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

                    for confidence, xyxy in zip(confidences, coordinates):
                        global_xyxy = draw_detection(
                            annotated,
                            xyxy,
                            float(confidence),
                            offset_x=x1,
                            offset_y=y1,
                        )
                        detection_rows.append(
                            {
                                "model": entry["key"],
                                "frame_index": frame_index,
                                "timestamp_seconds": frame_index / metadata["fps"],
                                "confidence": float(confidence),
                                "x1": global_xyxy[0],
                                "y1": global_xyxy[1],
                                "x2": global_xyxy[2],
                                "y2": global_xyxy[3],
                                "roi_x1": x1,
                                "roi_y1": y1,
                                "roi_x2": x2,
                                "roi_y2": y2,
                            }
                        )

                    draw_header(
                        annotated,
                        f"{entry['key']} | frame {frame_index + 1}/{metadata['frame_count']} | one 640x640 event crop",
                    )
                    entry["writer"].write(annotated)

            crop_writer.write(crop_preview)
            roi_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / metadata["fps"],
                    "roi_selected": int(roi is not None),
                    "roi_x1": roi.x1 if roi else "",
                    "roi_y1": roi.y1 if roi else "",
                    "roi_x2": roi.x2 if roi else "",
                    "roi_y2": roi.y2 if roi else "",
                    "positive_event_pixels": roi.positive_pixels if roi else 0,
                    "negative_event_pixels": roi.negative_pixels if roi else 0,
                    "crop_area_pixels": crop_area if roi else 0,
                    "single_model_area_ratio": crop_area / original_area if roi else 0.0,
                    "both_models_area_ratio": crop_area * len(MODEL_SPECS) / original_area
                    if roi
                    else 0.0,
                    **{
                        f"{key}_detections": value
                        for key, value in model_counts.items()
                    },
                }
            )

            frame_index += 1
            if frame_index % 100 == 0 or frame_index == metadata["frame_count"]:
                counts = ", ".join(
                    f"{entry['key']}={entry['detections']}" for entry in model_entries
                )
                print(
                    f"processed {frame_index}/{metadata['frame_count']}, "
                    f"event_rois={selected_frames}, detections: {counts}",
                    flush=True,
                )
    finally:
        capture.release()
        crop_writer.release()
        for entry in model_entries:
            entry["writer"].release()

    elapsed = time.perf_counter() - started
    model_summaries = []
    for entry in model_entries:
        confidences = entry["confidences"]
        model_times = entry["model_times_ms"]
        mean_model_time = statistics.fmean(model_times) if model_times else 0.0
        model_summaries.append(
            {
                "model": entry["key"],
                "weights": str(entry["weights"].resolve()),
                "weights_sha256": entry["weights_sha256"],
                "parameter_count": entry["parameters"],
                "detections": entry["detections"],
                "frames_with_detections": entry["frames_with_detections"],
                "mean_confidence": statistics.fmean(confidences) if confidences else 0.0,
                "max_confidence": max(confidences, default=0.0),
                "mean_model_time_ms_per_event_crop": mean_model_time,
                "model_fps_on_event_crops": 1000.0 / mean_model_time
                if mean_model_time
                else 0.0,
                "output_video": str(
                    (output_dir / f"{entry['key']}_event_roi.mp4").resolve()
                ),
            }
        )

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "video_metadata": metadata,
        "event_configuration": {
            "event_threshold": args.event_threshold,
            "blur_size": args.blur_size,
            "component_min_area": args.component_min_area,
            "minimum_positive_pixels_per_roi": args.min_positive_pixels,
            "minimum_negative_pixels_per_roi": args.min_negative_pixels,
            "pair_distance": args.pair_distance,
        },
        "roi_policy": {
            "maximum_rois_per_frame": 1,
            "crop_width": args.crop_width,
            "crop_height": args.crop_height,
            "crop_area_pixels": crop_area,
            "original_frame_area_pixels": original_area,
            "single_model_area_ratio": crop_area / original_area,
            "both_models_combined_area_ratio": crop_area
            * len(MODEL_SPECS)
            / original_area,
            "negative_events_required": True,
            "positive_events_required": True,
            "crop_materialized_once_and_reused": True,
        },
        "processed_frames": frame_index,
        "frames_with_event_roi": selected_frames,
        "event_roi_frame_ratio": selected_frames / frame_index if frame_index else 0.0,
        "wall_seconds": elapsed,
        "models": model_summaries,
        "crop_preview_video": str(
            (output_dir / "selected_event_roi_crops.mp4").resolve()
        ),
    }
    write_csv(output_dir / "event_roi_frames.csv", roi_rows)
    write_csv(output_dir / "detections.csv", detection_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
