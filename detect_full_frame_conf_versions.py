#!/usr/bin/env python3
"""Run one YOLO drone model directly on full video frames at several conf levels."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from detect_video_compare import drone_class_ids, sha256, video_metadata


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_WEIGHTS = Path(
    "/Users/eolande/vscode_project/poisson_image_editing/training_runs/"
    "yolov8n_drone_mps_8800/weights/epoch40.pt"
)
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "epoch40_direct_full_frame"
DEFAULT_THRESHOLDS = (0.25, 0.50, 0.60, 0.75)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--model-key", default="ours_yolov8n_poisson_epoch40")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS)
    )
    return parser.parse_args()


def open_writer(path: Path, metadata: dict) -> cv2.VideoWriter:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        metadata["fps"],
        (metadata["width"], metadata["height"]),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot create output video: {path}")
    return writer


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_detection(frame, xyxy: list[float], confidence: float) -> None:
    x1, y1, x2, y2 = (int(round(value)) for value in xyxy)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
    cv2.putText(
        frame,
        f"drone {confidence:.2f}",
        (x1, max(30, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    weights = args.weights.resolve()
    output_dir = args.output_dir.resolve()
    thresholds = tuple(sorted(set(args.thresholds)))
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = video_metadata(video)
    model = YOLO(str(weights))
    names = {int(key): str(value) for key, value in model.names.items()}
    class_ids = drone_class_ids(names)
    parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
    inference_conf = min(thresholds)

    writers = {}
    stats = {}
    for threshold in thresholds:
        name = f"{args.model_key}_direct_conf_{threshold:.2f}.mp4"
        writers[threshold] = open_writer(output_dir / name, metadata)
        stats[threshold] = {
            "detections": 0,
            "frames_with_detections": 0,
            "confidences": [],
            "output_video": str((output_dir / name).resolve()),
        }

    detection_rows = []
    frame_rows = []
    model_times_ms = []
    frame_index = 0
    started = time.perf_counter()

    try:
        results = model.predict(
            source=str(video),
            stream=True,
            device=args.device,
            imgsz=args.imgsz,
            conf=inference_conf,
            iou=args.iou,
            classes=class_ids,
            verbose=False,
        )
        for frame_index, result in enumerate(results):
            boxes = result.boxes
            confidences = (
                boxes.conf.detach().cpu().tolist() if boxes is not None else []
            )
            coordinates = (
                boxes.xyxy.detach().cpu().tolist() if boxes is not None else []
            )
            classes = boxes.cls.detach().cpu().tolist() if boxes is not None else []
            model_time_ms = sum(
                float(result.speed.get(key, 0.0))
                for key in ("preprocess", "inference", "postprocess")
            )
            model_times_ms.append(model_time_ms)

            frame_row = {
                "frame_index": frame_index,
                "timestamp_seconds": frame_index / metadata["fps"],
                "model_time_ms": model_time_ms,
            }
            for class_value, confidence, xyxy in zip(classes, confidences, coordinates):
                detection_rows.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_index / metadata["fps"],
                        "class_id": int(class_value),
                        "class_name": names[int(class_value)],
                        "confidence": float(confidence),
                        "x1": float(xyxy[0]),
                        "y1": float(xyxy[1]),
                        "x2": float(xyxy[2]),
                        "y2": float(xyxy[3]),
                    }
                )

            for threshold in thresholds:
                kept = [
                    (float(confidence), [float(value) for value in xyxy])
                    for confidence, xyxy in zip(confidences, coordinates)
                    if float(confidence) >= threshold
                ]
                annotated = result.orig_img.copy()
                for confidence, xyxy in kept:
                    draw_detection(annotated, xyxy, confidence)
                    stats[threshold]["confidences"].append(confidence)
                stats[threshold]["detections"] += len(kept)
                stats[threshold]["frames_with_detections"] += int(bool(kept))
                frame_row[f"detections_conf_{threshold:.2f}".replace(".", "p")] = len(
                    kept
                )
                cv2.rectangle(annotated, (16, 16), (1500, 84), (0, 0, 0), -1)
                cv2.putText(
                    annotated,
                    f"{args.model_key} | DIRECT FULL FRAME | conf={threshold:.2f} | "
                    f"frame {frame_index + 1}/{metadata['frame_count']} | detections={len(kept)}",
                    (32, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.05,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                writers[threshold].write(annotated)
            frame_rows.append(frame_row)

            processed = frame_index + 1
            if processed % 100 == 0 or processed == metadata["frame_count"]:
                counts = ", ".join(
                    f"conf{threshold:.2f}={stats[threshold]['detections']}"
                    for threshold in thresholds
                )
                print(
                    f"processed {processed}/{metadata['frame_count']} frames | {counts}",
                    flush=True,
                )
    finally:
        for writer in writers.values():
            writer.release()

    processed_frames = frame_index + 1 if model_times_ms else 0
    wall_seconds = time.perf_counter() - started
    mean_model_time = statistics.fmean(model_times_ms) if model_times_ms else 0.0
    rows = []
    for threshold in thresholds:
        item = stats[threshold]
        confidences = item.pop("confidences")
        rows.append(
            {
                "model": args.model_key,
                "confidence_threshold": threshold,
                "detections": item["detections"],
                "frames_with_detections": item["frames_with_detections"],
                "mean_confidence": (
                    statistics.fmean(confidences) if confidences else 0.0
                ),
                "max_confidence": max(confidences, default=0.0),
                "output_video": item["output_video"],
            }
        )

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "video_metadata": metadata,
        "model": args.model_key,
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "parameter_count": parameter_count,
        "class_names": names,
        "device": args.device,
        "imgsz": args.imgsz,
        "iou_threshold": args.iou,
        "inference_confidence_threshold": inference_conf,
        "processed_frames": processed_frames,
        "mean_model_time_ms_per_full_frame": mean_model_time,
        "model_fps_excluding_video_io": (
            1000.0 / mean_model_time if mean_model_time else 0.0
        ),
        "wall_seconds_including_video_io_and_four_encoders": wall_seconds,
        "wall_fps_including_video_io_and_four_encoders": (
            processed_frames / wall_seconds if wall_seconds else 0.0
        ),
        "results": rows,
        "method": (
            "YOLO receives every complete original video frame. No event ROI, crop, "
            "event overlay input, or event-consistency filter is used. Ultralytics "
            "letterboxes each full frame to imgsz for model inference and maps boxes "
            "back to original-frame coordinates."
        ),
    }
    write_csv(output_dir / "detections.csv", detection_rows)
    write_csv(output_dir / "frame_metrics.csv", frame_rows)
    write_csv(output_dir / "threshold_summary.csv", rows)
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
