#!/usr/bin/env python3
"""Run two YOLOv8 drone detectors on the same video and save auditable outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "yolo_video_detection"
DEFAULT_MODELS = (
    (
        "ours_yolov8n_poisson",
        Path(
            "/Users/eolande/vscode_project/poisson_image_editing/training_runs/"
            "yolov8n_drone_mps_8800/weights/best.pt"
        ),
    ),
    ("online_yolov8_contrast", PROJECT_DIR / "yolov8_best_contrast.pt"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_metadata(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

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


def drone_class_ids(names: dict[int, str]) -> list[int]:
    accepted = {"drone", "uav", "unmanned aerial vehicle", "无人机"}
    class_ids = [class_id for class_id, name in names.items() if name.lower() in accepted]
    if not class_ids:
        raise RuntimeError(f"No drone class found in model names: {names}")
    return class_ids


def mean_or_zero(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def run_model(
    model_key: str,
    weights: Path,
    video: Path,
    output_dir: Path,
    metadata: dict,
    device: str,
    imgsz: int,
    conf: float,
    iou: float,
    frame_rows: list[dict],
    detection_rows: list[dict],
) -> dict:
    if not weights.is_file():
        raise FileNotFoundError(weights)

    model = YOLO(str(weights))
    names = {int(key): str(value) for key, value in model.names.items()}
    class_ids = drone_class_ids(names)
    parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
    output_video = output_dir / f"{model_key}.mp4"
    writer = open_writer(output_video, metadata)

    total_detections = 0
    frames_with_detections = 0
    all_confidences: list[float] = []
    speed_totals: list[float] = []
    started = time.perf_counter()

    try:
        results = model.predict(
            source=str(video),
            stream=True,
            device=device,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            classes=class_ids,
            verbose=False,
        )

        for frame_index, result in enumerate(results):
            boxes = result.boxes
            confidences = boxes.conf.detach().cpu().tolist() if boxes is not None else []
            class_values = boxes.cls.detach().cpu().tolist() if boxes is not None else []
            coordinates = boxes.xyxy.detach().cpu().tolist() if boxes is not None else []
            detection_count = len(confidences)

            total_detections += detection_count
            frames_with_detections += int(detection_count > 0)
            all_confidences.extend(float(value) for value in confidences)

            speed = {key: float(value) for key, value in result.speed.items()}
            model_time_ms = sum(
                speed.get(key, 0.0) for key in ("preprocess", "inference", "postprocess")
            )
            speed_totals.append(model_time_ms)

            frame_rows.append(
                {
                    "model": model_key,
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / metadata["fps"],
                    "detection_count": detection_count,
                    "max_confidence": max(confidences) if confidences else "",
                    "mean_confidence": mean_or_zero(confidences) if confidences else "",
                    "model_time_ms": model_time_ms,
                }
            )

            for class_value, confidence, xyxy in zip(class_values, confidences, coordinates):
                x1, y1, x2, y2 = (float(value) for value in xyxy)
                detection_rows.append(
                    {
                        "model": model_key,
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_index / metadata["fps"],
                        "class_id": int(class_value),
                        "class_name": names[int(class_value)],
                        "confidence": float(confidence),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                    }
                )

            annotated = result.plot(line_width=3, font_size=16)
            cv2.rectangle(annotated, (16, 16), (830, 78), (0, 0, 0), -1)
            cv2.putText(
                annotated,
                f"{model_key} | frame {frame_index + 1}/{metadata['frame_count']}",
                (32, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.25,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(annotated)

            if (frame_index + 1) % 100 == 0 or frame_index + 1 == metadata["frame_count"]:
                print(
                    f"[{model_key}] {frame_index + 1}/{metadata['frame_count']} frames, "
                    f"detections={total_detections}",
                    flush=True,
                )
    finally:
        writer.release()

    elapsed = time.perf_counter() - started
    processed_frames = sum(1 for row in frame_rows if row["model"] == model_key)
    mean_model_time_ms = mean_or_zero(speed_totals)
    return {
        "model": model_key,
        "weights": str(weights.resolve()),
        "weights_sha256": sha256(weights),
        "class_names": names,
        "parameter_count": parameter_count,
        "device": device,
        "imgsz": imgsz,
        "confidence_threshold": conf,
        "iou_threshold": iou,
        "output_video": str(output_video.resolve()),
        "processed_frames": processed_frames,
        "frames_with_detections": frames_with_detections,
        "detection_frame_ratio": frames_with_detections / processed_frames if processed_frames else 0.0,
        "total_detections": total_detections,
        "mean_confidence": mean_or_zero(all_confidences),
        "median_confidence": statistics.median(all_confidences) if all_confidences else 0.0,
        "max_confidence": max(all_confidences, default=0.0),
        "mean_model_time_ms_per_frame": mean_model_time_ms,
        "model_fps_excluding_video_io": 1000.0 / mean_model_time_ms if mean_model_time_ms else 0.0,
        "wall_seconds_including_video_io": elapsed,
        "wall_fps_including_video_io": processed_frames / elapsed if elapsed else 0.0,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.video = args.video.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")

    metadata = video_metadata(args.video)
    frame_rows: list[dict] = []
    detection_rows: list[dict] = []
    summaries = []

    for model_key, weights in DEFAULT_MODELS:
        summaries.append(
            run_model(
                model_key=model_key,
                weights=weights,
                video=args.video,
                output_dir=args.output_dir,
                metadata=metadata,
                device=args.device,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                frame_rows=frame_rows,
                detection_rows=detection_rows,
            )
        )

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(args.video),
        "video_metadata": metadata,
        "models": summaries,
        "note": "Detection counts are model outputs, not ground-truth accuracy metrics.",
    }
    (args.output_dir / "comparison_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_csv(args.output_dir / "frame_metrics.csv", frame_rows)
    write_csv(args.output_dir / "detections.csv", detection_rows)
    write_csv(args.output_dir / "comparison_summary.csv", summaries)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
