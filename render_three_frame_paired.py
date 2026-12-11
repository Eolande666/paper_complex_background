#!/usr/bin/env python3
"""Render motion-compensated three-frame paired ROIs with short WATCH bridging."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from event_roi_yolo_compare import get_video_metadata, open_writer
from motion_event_variants import (
    MotionCompensatedThreeFrameDiffer,
    MotionWatchTracker,
    select_grouped_motion_rois,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "three_frame_paired_optimized"
LEGACY_SUPPRESSION_MASK = (
    PROJECT_DIR
    / "output"
    / "motion_event_variants_optimized"
    / "background_suppression_mask.png"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--suppression-mask", type=Path)
    parser.add_argument("--threshold", type=int, default=12)
    parser.add_argument("--maximum-displacement", type=float, default=520.0)
    parser.add_argument("--maximum-pair-distance", type=float, default=480.0)
    parser.add_argument("--minimum-crop-size", type=int, default=384)
    parser.add_argument("--maximum-crop-size", type=int, default=896)
    parser.add_argument("--context-margin", type=int, default=48)
    parser.add_argument("--fragment-distance", type=float, default=128.0)
    parser.add_argument("--max-rois", type=int, default=4)
    parser.add_argument("--watch-ttl", type=int, default=6)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve_suppression_mask(args: argparse.Namespace, output_dir: Path) -> Path:
    target = output_dir / "three_frame_suppression_mask.png"
    if args.suppression_mask is not None:
        source = args.suppression_mask.resolve()
    elif target.is_file():
        return target
    else:
        source = LEGACY_SUPPRESSION_MASK.resolve()
    if not source.is_file():
        raise FileNotFoundError(
            "A stationary-background suppression mask is required: " f"{source}"
        )
    if source != target:
        shutil.copy2(source, target)
    return target


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = get_video_metadata(video)
    suppression_path = resolve_suppression_mask(args, output_dir)
    suppression_mask = cv2.imread(str(suppression_path), cv2.IMREAD_GRAYSCALE)
    if suppression_mask is None:
        raise RuntimeError(f"Could not read suppression mask: {suppression_path}")
    if suppression_mask.shape != (metadata["height"], metadata["width"]):
        raise ValueError(
            f"Suppression mask size {suppression_mask.shape[::-1]} does not match video"
        )
    valid_motion_mask = cv2.bitwise_not(suppression_mask)

    differ = MotionCompensatedThreeFrameDiffer(
        threshold=args.threshold,
        blur_size=3,
        maximum_displacement=args.maximum_displacement,
    )
    tracker = MotionWatchTracker(
        crop_width=args.minimum_crop_size,
        crop_height=args.minimum_crop_size,
        max_rois=args.max_rois,
        max_ttl=args.watch_ttl,
        min_hits=3,
        min_watch_speed=3.0,
        match_distance=max(360.0, args.maximum_displacement * 1.25),
        roi_iou_threshold=0.05,
        maximum_crop_size=args.maximum_crop_size,
        context_margin=args.context_margin,
    )

    output_video = output_dir / "three_frame_paired_watch.mp4"
    writer = open_writer(
        output_video,
        metadata["fps"],
        (metadata["width"], metadata["height"]),
    )
    capture = cv2.VideoCapture(str(video))
    frame_rows: list[dict] = []
    roi_rows: list[dict] = []
    previous_centers: list[tuple[float, float]] = []
    empty_streak = 0
    frame_index = 0
    event_roi_total = 0
    watch_roi_total = 0
    frames_with_watch = 0
    total_crop_area = 0
    maximum_crop_area = 0
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            positive, negative = differ.detect(frame)
            positive = cv2.bitwise_and(positive, valid_motion_mask)
            negative = cv2.bitwise_and(negative, valid_motion_mask)
            proposals = select_grouped_motion_rois(
                positive,
                negative,
                minimum_crop_size=args.minimum_crop_size,
                maximum_crop_size=args.maximum_crop_size,
                context_margin=args.context_margin,
                max_rois=args.max_rois,
                maximum_pair_distance=args.maximum_pair_distance,
                fragment_distance=args.fragment_distance,
                previous_centers=previous_centers,
                source_name="three_frame_paired",
            )
            if proposals:
                previous_centers = [roi.tracking_anchor for roi in proposals]
                empty_streak = 0
            else:
                empty_streak += 1
                if empty_streak >= args.watch_ttl:
                    previous_centers = []
            rois = tracker.update(
                proposals,
                metadata["width"],
                metadata["height"],
                negative_mask=negative,
            )

            event_count = sum(roi.source != "watch" for roi in rois)
            watch_count = sum(roi.source == "watch" for roi in rois)
            frame_crop_area = sum(
                (roi.x2 - roi.x1) * (roi.y2 - roi.y1) for roi in rois
            )
            event_roi_total += event_count
            watch_roi_total += watch_count
            frames_with_watch += int(bool(watch_count))
            total_crop_area += frame_crop_area
            maximum_crop_area = max(maximum_crop_area, frame_crop_area)
            frame_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / metadata["fps"],
                    "event_rois": event_count,
                    "watch_rois": watch_count,
                    "total_rois": len(rois),
                    "crop_area_pixels": frame_crop_area,
                    "crop_area_ratio": frame_crop_area
                    / (metadata["width"] * metadata["height"]),
                }
            )

            overlay = np.zeros_like(frame)
            overlay[positive > 0] = (0, 0, 255)
            overlay[negative > 0] = (255, 0, 0)
            annotated = cv2.addWeighted(frame, 1.0, overlay, 0.48, 0)
            for roi_index, roi in enumerate(rois, start=1):
                is_watch = roi.source == "watch"
                color = (255, 0, 255) if is_watch else (0, 255, 255)
                width = roi.x2 - roi.x1
                height = roi.y2 - roi.y1
                cv2.rectangle(
                    annotated, (roi.x1, roi.y1), (roi.x2, roi.y2), color, 5
                )
                if is_watch:
                    label = (
                        f"WATCH id={roi.track_id} age={roi.watch_age} "
                        f"{width}x{height}"
                    )
                elif roi.source == "three_frame_merged":
                    label = f"3F MERGED id={roi.track_id} {width}x{height}"
                else:
                    label = f"3F PAIRED id={roi.track_id} {width}x{height}"
                cv2.putText(
                    annotated,
                    label,
                    (roi.x1, max(35, roi.y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                roi_rows.append(
                    {
                        "variant": "three_frame_paired_watch",
                        "frame_index": frame_index,
                        "timestamp_seconds": frame_index / metadata["fps"],
                        "roi_index": roi_index,
                        "x1": roi.x1,
                        "y1": roi.y1,
                        "x2": roi.x2,
                        "y2": roi.y2,
                        "width": width,
                        "height": height,
                        "source": roi.source,
                        "track_id": roi.track_id,
                        "watch_age": roi.watch_age,
                        "score": roi.score,
                        "positive_event_pixels": roi.positive_pixels,
                        "negative_event_pixels": roi.negative_pixels,
                        "negative_x1": roi.negative_x1,
                        "negative_y1": roi.negative_y1,
                        "negative_x2": roi.negative_x2,
                        "negative_y2": roi.negative_y2,
                        "negative_center_x": roi.negative_center_x,
                        "negative_center_y": roi.negative_center_y,
                        "negative_hard_contained": (
                            not roi.has_negative_bounds
                            or (
                                roi.x1 <= roi.negative_x1
                                and roi.y1 <= roi.negative_y1
                                and roi.x2 >= roi.negative_x2
                                and roi.y2 >= roi.negative_y2
                            )
                        ),
                    }
                )

            cv2.rectangle(annotated, (16, 16), (1770, 86), (0, 0, 0), -1)
            cv2.putText(
                annotated,
                f"3-frame motion-compensated + polarity-paired | frame "
                f"{frame_index + 1}/{metadata['frame_count']} | event={event_count} "
                f"watch={watch_count} | red=positive blue=negative",
                (32, 63),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.94,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(annotated)
            frame_index += 1
            if frame_index % 100 == 0 or frame_index == metadata["frame_count"]:
                print(
                    f"rendered paired three-frame {frame_index}/{metadata['frame_count']}",
                    flush=True,
                )
    finally:
        capture.release()
        writer.release()

    original_area = metadata["width"] * metadata["height"]
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "video_metadata": metadata,
        "processed_frames": frame_index,
        "variant": "three_frame_motion_compensated_polarity_paired_watch",
        "parameters": {
            "threshold": args.threshold,
            "maximum_inter_frame_displacement_pixels": args.maximum_displacement,
            "maximum_positive_negative_pair_distance_pixels": args.maximum_pair_distance,
            "minimum_crop_size": args.minimum_crop_size,
            "maximum_crop_size": args.maximum_crop_size,
            "context_margin": args.context_margin,
            "same_target_fragment_distance": args.fragment_distance,
            "maximum_rois_per_frame": args.max_rois,
            "watch_ttl_frames": args.watch_ttl,
            "watch_duration_seconds": args.watch_ttl / metadata["fps"],
            "minimum_watch_track_hits": 3,
            "minimum_watch_speed_pixels_per_frame": 3.0,
        },
        "event_rois": event_roi_total,
        "watch_rois": watch_roi_total,
        "average_rois_per_frame": (event_roi_total + watch_roi_total) / frame_index,
        "frames_with_watch": frames_with_watch,
        "average_crop_area_ratio": total_crop_area / frame_index / original_area,
        "maximum_crop_area_ratio": maximum_crop_area / original_area,
        "wall_seconds": time.perf_counter() - started,
        "output_video": str(output_video.resolve()),
        "roi_csv": str((output_dir / "three_frame_paired_watch_rois.csv").resolve()),
        "suppression_mask": str(suppression_path.resolve()),
    }
    write_csv(output_dir / "three_frame_paired_watch_rois.csv", roi_rows)
    write_csv(output_dir / "three_frame_paired_watch_frames.csv", frame_rows)
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
