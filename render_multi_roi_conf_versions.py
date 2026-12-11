#!/usr/bin/env python3
"""Render multiple confidence-threshold videos from one fixed multi-ROI inference run."""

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

from event_roi_yolo_compare import draw_detection, draw_header, get_video_metadata, open_writer
from main import SignedFrameDiffer


PROJECT_DIR = Path(__file__).resolve().parent
VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
SOURCE_DIR = PROJECT_DIR / "output" / "event_multi_roi_yolo_detection"
OUTPUT_DIR = PROJECT_DIR / "output" / "event_multi_roi_conf_versions"
THRESHOLDS = (0.25, 0.50, 0.75)
MODEL_KEYS = ("ours_yolov8n_poisson", "online_yolov8_contrast")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--model-keys", nargs="+", default=list(MODEL_KEYS))
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(THRESHOLDS),
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--summary-suffix", default="")
    return parser.parse_args()


def read_grouped_csv(path: Path, key: str) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row[key])].append(row)
    return dict(grouped)


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    source_dir = args.source_dir.resolve()
    model_keys = tuple(args.model_keys)
    output_dir = args.output_dir.resolve()
    thresholds = tuple(args.thresholds)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = get_video_metadata(video)
    rois_by_frame = read_grouped_csv(source_dir / "event_rois.csv", "frame_index")
    detections_by_frame = read_grouped_csv(source_dir / "detections.csv", "frame_index")
    source_summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    source_models = {item["model"]: item for item in source_summary["models"]}
    unknown_models = [key for key in model_keys if key not in source_models]
    if unknown_models:
        raise ValueError(f"Models not present in source summary: {unknown_models}")

    writers = {}
    stats = {}
    for model_key in model_keys:
        for threshold in thresholds:
            name = f"{model_key}_conf_{threshold:.2f}.mp4"
            writers[(model_key, threshold)] = open_writer(
                output_dir / name,
                metadata["fps"],
                (metadata["width"], metadata["height"]),
            )
            stats[(model_key, threshold)] = {
                "detections": 0,
                "frames_with_detections": 0,
                "confidences": [],
                "output_video": str((output_dir / name).resolve()),
            }

    capture = cv2.VideoCapture(str(video))
    differ = SignedFrameDiffer(threshold=20, blur_size=5, min_area=20)
    frame_index = 0
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            positive_mask, negative_mask, _ = differ.detect(frame)
            roi_rows = rois_by_frame.get(frame_index, [])

            event_overlay = np.zeros_like(frame)
            for roi_row in roi_rows:
                x1 = int(roi_row["x1"])
                y1 = int(roi_row["y1"])
                x2 = int(roi_row["x2"])
                y2 = int(roi_row["y2"])
                positive_crop = positive_mask[y1:y2, x1:x2]
                negative_crop = negative_mask[y1:y2, x1:x2]
                event_view = event_overlay[y1:y2, x1:x2]
                event_view[positive_crop > 0] = (0, 0, 255)
                event_view[negative_crop > 0] = (255, 0, 0)

            base = cv2.addWeighted(frame, 1.0, event_overlay, 0.40, 0)
            for roi_row in roi_rows:
                x1 = int(roi_row["x1"])
                y1 = int(roi_row["y1"])
                x2 = int(roi_row["x2"])
                y2 = int(roi_row["y2"])
                roi_index = int(roi_row["roi_index"])
                cv2.rectangle(base, (x1, y1), (x2, y2), (0, 255, 255), 5)
                cv2.putText(
                    base,
                    f"ROI {roi_index} p={roi_row['positive_event_pixels']} n={roi_row['negative_event_pixels']}",
                    (x1, max(35, y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            frame_detections = detections_by_frame.get(frame_index, [])
            for model_key in model_keys:
                model_detections = [
                    row for row in frame_detections if row["model"] == model_key
                ]
                for threshold in thresholds:
                    kept = [
                        row
                        for row in model_detections
                        if float(row["confidence"]) >= threshold
                    ]
                    annotated = base.copy()
                    for row in kept:
                        confidence = float(row["confidence"])
                        draw_detection(
                            annotated,
                            [
                                float(row["x1"]),
                                float(row["y1"]),
                                float(row["x2"]),
                                float(row["y2"]),
                            ],
                            confidence,
                            offset_x=0,
                            offset_y=0,
                        )
                        stats[(model_key, threshold)]["confidences"].append(confidence)
                    stats[(model_key, threshold)]["detections"] += len(kept)
                    stats[(model_key, threshold)]["frames_with_detections"] += int(
                        bool(kept)
                    )
                    state = (
                        f"{len(roi_rows)} event ROIs | detections={len(kept)}"
                        if roi_rows
                        else "YOLO skipped: no paired event ROI"
                    )
                    draw_header(
                        annotated,
                        f"{model_key} | conf={threshold:.2f} | frame {frame_index + 1}/{metadata['frame_count']} | {state}",
                    )
                    writers[(model_key, threshold)].write(annotated)

            frame_index += 1
            if frame_index % 100 == 0 or frame_index == metadata["frame_count"]:
                print(f"rendered {frame_index}/{metadata['frame_count']} frames", flush=True)
    finally:
        capture.release()
        for writer in writers.values():
            writer.release()

    rows = []
    for model_key in model_keys:
        for threshold in thresholds:
            item = stats[(model_key, threshold)]
            confidences = item.pop("confidences")
            rows.append(
                {
                    "model": model_key,
                    "confidence_threshold": threshold,
                    "weights": source_models[model_key]["weights"],
                    "weights_sha256": source_models[model_key]["weights_sha256"],
                    "detections": item["detections"],
                    "frames_with_detections": item["frames_with_detections"],
                    "mean_confidence": statistics.fmean(confidences)
                    if confidences
                    else 0.0,
                    "max_confidence": max(confidences, default=0.0),
                    "output_video": item["output_video"],
                }
            )

    summary_suffix = f"_{args.summary_suffix}" if args.summary_suffix else ""
    with (output_dir / f"threshold_summary{summary_suffix}.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source_inference_summary": str((source_dir / "summary.json").resolve()),
        "source_detections": str((source_dir / "detections.csv").resolve()),
        "thresholds": list(thresholds),
        "processed_frames": frame_index,
        "wall_seconds": time.perf_counter() - started,
        "results": rows,
        "method": (
            "All versions use the same fixed model predictions and event ROIs. "
            "Only the confidence cutoff changes."
        ),
    }
    (output_dir / f"summary{summary_suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
