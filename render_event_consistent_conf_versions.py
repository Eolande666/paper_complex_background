#!/usr/bin/env python3
"""Filter fixed YOLO predictions by local signed-event evidence and render videos."""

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

from event_consistency import assess_event_consistency, event_integral
from event_roi_yolo_compare import draw_detection, draw_header, get_video_metadata, open_writer
from main import SignedFrameDiffer


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_SOURCE_DIR = PROJECT_DIR / "output" / "event_multi_roi_yolo_detection"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "event_consistent_conf_versions"
DEFAULT_THRESHOLDS = (0.25, 0.50, 0.60, 0.75)
MODEL_KEYS = ("ours_yolov8n_poisson", "online_yolov8_contrast")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS)
    )
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--event-threshold", type=int, default=20)
    parser.add_argument("--blur-size", type=int, default=5)
    parser.add_argument("--component-min-area", type=int, default=20)
    parser.add_argument("--event-expand-ratio", type=float, default=0.25)
    parser.add_argument("--event-min-margin", type=int, default=12)
    parser.add_argument("--event-max-margin", type=int, default=48)
    parser.add_argument("--min-polarity-pixels", type=int, default=8)
    parser.add_argument("--min-polarity-density", type=float, default=0.0002)
    parser.add_argument("--min-bbox-event-pixels", type=int, default=8)
    parser.add_argument("--min-bbox-event-density", type=float, default=0.01)
    parser.add_argument("--min-polarity-balance", type=float, default=0.02)
    return parser.parse_args()


def read_grouped_csv(path: Path, key: str) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row[key])].append(row)
    return dict(grouped)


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
    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    thresholds = tuple(sorted(set(args.thresholds)))
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = get_video_metadata(video)
    rois_by_frame = read_grouped_csv(source_dir / "event_rois.csv", "frame_index")
    detections_by_frame = read_grouped_csv(source_dir / "detections.csv", "frame_index")
    source_summary = json.loads((source_dir / "summary.json").read_text(encoding="utf-8"))
    source_models = {item["model"]: item for item in source_summary["models"]}

    writers = {}
    stats = {}
    for model_key in MODEL_KEYS:
        for threshold in thresholds:
            video_name = f"{model_key}_conf_{threshold:.2f}_event_consistent.mp4"
            if not args.analysis_only:
                writers[(model_key, threshold)] = open_writer(
                    output_dir / video_name,
                    metadata["fps"],
                    (metadata["width"], metadata["height"]),
                )
            stats[(model_key, threshold)] = {
                "source_detections": 0,
                "event_consistent_detections": 0,
                "rejected_by_event_consistency": 0,
                "source_frames_with_detections": 0,
                "frames_with_event_consistent_detections": 0,
                "confidences": [],
                "output_video": (
                    str((output_dir / video_name).resolve())
                    if not args.analysis_only
                    else ""
                ),
            }

    capture = cv2.VideoCapture(str(video))
    differ = SignedFrameDiffer(
        threshold=args.event_threshold,
        blur_size=args.blur_size,
        min_area=args.component_min_area,
    )
    audit_rows = []
    frame_index = 0
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            positive_mask, negative_mask, _ = differ.detect(frame)
            positive_integral = event_integral(positive_mask)
            negative_integral = event_integral(negative_mask)
            roi_rows = rois_by_frame.get(frame_index, [])
            source_rows = detections_by_frame.get(frame_index, [])
            assessed_by_model: dict[str, list[tuple[dict, dict]]] = {
                model_key: [] for model_key in MODEL_KEYS
            }

            for row in source_rows:
                xyxy = [
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row["x2"]),
                    float(row["y2"]),
                ]
                assessment = assess_event_consistency(
                    xyxy,
                    positive_integral,
                    negative_integral,
                    expand_ratio=args.event_expand_ratio,
                    min_margin=args.event_min_margin,
                    max_margin=args.event_max_margin,
                    min_polarity_pixels=args.min_polarity_pixels,
                    min_polarity_density=args.min_polarity_density,
                    min_bbox_event_pixels=args.min_bbox_event_pixels,
                    min_bbox_event_density=args.min_bbox_event_density,
                    min_polarity_balance=args.min_polarity_balance,
                )
                assessment_dict = assessment.to_dict()
                assessed_by_model[row["model"]].append((row, assessment_dict))
                audit_rows.append(
                    {
                        **row,
                        "event_consistent": assessment.passed,
                        "event_filter_reason": assessment.reason,
                        **{
                            key: value
                            for key, value in assessment_dict.items()
                            if key not in {"passed", "reason"}
                        },
                    }
                )

            base = None
            if not args.analysis_only:
                event_overlay = np.zeros_like(frame)
                for roi_row in roi_rows:
                    x1 = int(roi_row["x1"])
                    y1 = int(roi_row["y1"])
                    x2 = int(roi_row["x2"])
                    y2 = int(roi_row["y2"])
                    event_view = event_overlay[y1:y2, x1:x2]
                    event_view[positive_mask[y1:y2, x1:x2] > 0] = (0, 0, 255)
                    event_view[negative_mask[y1:y2, x1:x2] > 0] = (255, 0, 0)
                base = cv2.addWeighted(frame, 1.0, event_overlay, 0.40, 0)
                for roi_row in roi_rows:
                    x1 = int(roi_row["x1"])
                    y1 = int(roi_row["y1"])
                    x2 = int(roi_row["x2"])
                    y2 = int(roi_row["y2"])
                    cv2.rectangle(base, (x1, y1), (x2, y2), (0, 255, 255), 5)

            for model_key in MODEL_KEYS:
                model_rows = assessed_by_model[model_key]
                for threshold in thresholds:
                    candidates = [
                        (row, assessment)
                        for row, assessment in model_rows
                        if float(row["confidence"]) >= threshold
                    ]
                    kept = [
                        (row, assessment)
                        for row, assessment in candidates
                        if assessment["passed"]
                    ]
                    item = stats[(model_key, threshold)]
                    item["source_detections"] += len(candidates)
                    item["event_consistent_detections"] += len(kept)
                    item["rejected_by_event_consistency"] += len(candidates) - len(kept)
                    item["source_frames_with_detections"] += int(bool(candidates))
                    item["frames_with_event_consistent_detections"] += int(bool(kept))
                    item["confidences"].extend(
                        float(row["confidence"]) for row, _ in kept
                    )

                    if args.analysis_only:
                        continue
                    annotated = base.copy()
                    for row, _ in kept:
                        draw_detection(
                            annotated,
                            [
                                float(row["x1"]),
                                float(row["y1"]),
                                float(row["x2"]),
                                float(row["y2"]),
                            ],
                            float(row["confidence"]),
                            offset_x=0,
                            offset_y=0,
                        )
                    state = (
                        f"{len(roi_rows)} event ROIs | YOLO={len(candidates)} | "
                        f"event-confirmed={len(kept)}"
                        if roi_rows
                        else "YOLO skipped: no paired event ROI"
                    )
                    draw_header(
                        annotated,
                        f"{model_key} | conf={threshold:.2f} | "
                        f"frame {frame_index + 1}/{metadata['frame_count']} | {state}",
                    )
                    writers[(model_key, threshold)].write(annotated)

            frame_index += 1
            if frame_index % 100 == 0 or frame_index == metadata["frame_count"]:
                action = "analyzed" if args.analysis_only else "rendered"
                print(f"{action} {frame_index}/{metadata['frame_count']} frames", flush=True)
    finally:
        capture.release()
        for writer in writers.values():
            writer.release()

    summary_rows = []
    for model_key in MODEL_KEYS:
        for threshold in thresholds:
            item = stats[(model_key, threshold)]
            confidences = item.pop("confidences")
            source_count = item["source_detections"]
            kept_count = item["event_consistent_detections"]
            summary_rows.append(
                {
                    "model": model_key,
                    "confidence_threshold": threshold,
                    "weights": source_models[model_key]["weights"],
                    "weights_sha256": source_models[model_key]["weights_sha256"],
                    **item,
                    "retention_rate": kept_count / source_count if source_count else 0.0,
                    "mean_kept_confidence": (
                        statistics.fmean(confidences) if confidences else 0.0
                    ),
                    "max_kept_confidence": max(confidences, default=0.0),
                }
            )

    write_csv(output_dir / "detection_event_consistency.csv", audit_rows)
    write_csv(output_dir / "threshold_summary.csv", summary_rows)
    parameters = {
        "event_threshold": args.event_threshold,
        "blur_size": args.blur_size,
        "component_min_area": args.component_min_area,
        "event_expand_ratio": args.event_expand_ratio,
        "event_min_margin": args.event_min_margin,
        "event_max_margin": args.event_max_margin,
        "min_polarity_pixels": args.min_polarity_pixels,
        "min_polarity_density": args.min_polarity_density,
        "min_bbox_event_pixels": args.min_bbox_event_pixels,
        "min_bbox_event_density": args.min_bbox_event_density,
        "min_polarity_balance": args.min_polarity_balance,
    }
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "source_inference_summary": str((source_dir / "summary.json").resolve()),
        "source_detections": str((source_dir / "detections.csv").resolve()),
        "processed_frames": frame_index,
        "thresholds": list(thresholds),
        "analysis_only": args.analysis_only,
        "wall_seconds": time.perf_counter() - started,
        "event_consistency_parameters": parameters,
        "results": summary_rows,
        "method": (
            "YOLO runs only on original-frame crops selected by paired signed events. "
            "A prediction is retained only when its own box has sufficient event density "
            "and its capped local support region contains enough positive and negative "
            "events with a non-degenerate polarity balance."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
