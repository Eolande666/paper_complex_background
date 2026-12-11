#!/usr/bin/env python3
"""Render and measure motion-event ROI variants for fast, small drone targets."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from event_roi_yolo_compare import get_video_metadata, open_writer
from motion_event_variants import (
    MotionRoi,
    MotionWatchTracker,
    StaticBackgroundSignedDiffer,
    ThreeFrameSignedDiffer,
    TwoFrameSignedDiffer,
    combine_signed_masks,
    select_motion_rois,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output" / "motion_event_variants_optimized"
DEFAULT_REFERENCE_DETECTIONS = (
    PROJECT_DIR / "output" / "epoch40_direct_full_frame" / "detections.csv"
)
VARIANT_NAMES = (
    "two_frame_signed",
    "three_frame_intersection",
    "three_frame_union_watch",
    "mog2_background_watch",
    "hybrid_fast_small_watch",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--reference-detections", type=Path, default=DEFAULT_REFERENCE_DETECTIONS
    )
    parser.add_argument("--reference-conf", type=float, default=0.75)
    parser.add_argument("--threshold", type=int, default=12)
    parser.add_argument("--background-threshold", type=int, default=16)
    parser.add_argument("--crop-width", type=int, default=640)
    parser.add_argument("--crop-height", type=int, default=640)
    parser.add_argument("--max-rois", type=int, default=4)
    parser.add_argument("--watch-ttl", type=int, default=6)
    parser.add_argument("--hot-pixel-ratio", type=float, default=0.06)
    parser.add_argument("--static-edge-dilate", type=int, default=5)
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_mog2_background(
    video: Path,
    frame_count: int,
    activity_threshold: int,
    hot_pixel_ratio: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    capture = cv2.VideoCapture(str(video))
    subtractor = cv2.createBackgroundSubtractorMOG2(
        history=max(500, frame_count),
        varThreshold=16,
        detectShadows=False,
    )
    started = time.perf_counter()
    frame_index = 0
    previous_gray = None
    activity_counts = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        subtractor.apply(frame, learningRate=-1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        if activity_counts is None:
            activity_counts = np.zeros_like(gray, dtype=np.uint16)
        if previous_gray is not None:
            changed = cv2.absdiff(gray, previous_gray) >= activity_threshold
            activity_counts += changed.astype(np.uint16)
        previous_gray = gray
        frame_index += 1
        if frame_index % 200 == 0 or frame_index == frame_count:
            print(f"MOG2 learned {frame_index}/{frame_count} frames", flush=True)
    capture.release()
    background = subtractor.getBackgroundImage()
    if background is None:
        raise RuntimeError("MOG2 did not produce a background image")
    hot_count = max(3, int(round(max(1, frame_count - 1) * hot_pixel_ratio)))
    hot_mask = np.where(activity_counts >= hot_count, 255, 0).astype(np.uint8)
    hot_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hot_mask = cv2.dilate(hot_mask, hot_kernel, iterations=1)
    return background, hot_mask, time.perf_counter() - started


def read_reference_centers(path: Path, confidence: float) -> dict[int, list[tuple[float, float]]]:
    if not path.is_file():
        return {}
    grouped: dict[int, list[tuple[float, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if float(row["confidence"]) < confidence:
                continue
            grouped[int(row["frame_index"])].append(
                (
                    (float(row["x1"]) + float(row["x2"])) / 2.0,
                    (float(row["y1"]) + float(row["y2"])) / 2.0,
                )
            )
    return dict(grouped)


def covers(roi: MotionRoi, point: tuple[float, float]) -> bool:
    return roi.x1 <= point[0] <= roi.x2 and roi.y1 <= point[1] <= roi.y2


def annotate_variant(
    frame: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    rois: list[MotionRoi],
    variant_name: str,
    frame_index: int,
    frame_count: int,
) -> np.ndarray:
    event_overlay = np.zeros_like(frame)
    event_overlay[positive > 0] = (0, 0, 255)
    event_overlay[negative > 0] = (255, 0, 0)
    annotated = cv2.addWeighted(frame, 1.0, event_overlay, 0.48, 0)
    for roi_index, roi in enumerate(rois, start=1):
        is_watch = roi.source == "watch"
        color = (255, 0, 255) if is_watch else (0, 255, 255)
        thickness = 4 if is_watch else 5
        cv2.rectangle(annotated, (roi.x1, roi.y1), (roi.x2, roi.y2), color, thickness)
        state = (
            f"WATCH id={roi.track_id} age={roi.watch_age}"
            if is_watch
            else f"ROI {roi_index} {roi.source} id={roi.track_id}"
        )
        cv2.putText(
            annotated,
            state,
            (roi.x1, max(35, roi.y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            color,
            2,
            cv2.LINE_AA,
        )
    event_count = sum(roi.source != "watch" for roi in rois)
    watch_count = sum(roi.source == "watch" for roi in rois)
    cv2.rectangle(annotated, (16, 16), (1540, 86), (0, 0, 0), -1)
    cv2.putText(
        annotated,
        f"{variant_name} | frame {frame_index + 1}/{frame_count} | "
        f"event ROI={event_count} | watch={watch_count}",
        (32, 63),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.05,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def main() -> None:
    args = parse_args()
    video = args.video.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = get_video_metadata(video)
    background, hot_motion_mask, background_seconds = build_mog2_background(
        video,
        metadata["frame_count"],
        args.threshold,
        args.hot_pixel_ratio,
    )
    background_path = output_dir / "mog2_static_background.jpg"
    if not cv2.imwrite(str(background_path), background):
        raise RuntimeError(f"Could not save background: {background_path}")
    background_gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    static_edges = cv2.Canny(background_gray, 50, 140)
    edge_size = max(1, args.static_edge_dilate)
    if edge_size % 2 == 0:
        edge_size += 1
    edge_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (edge_size, edge_size)
    )
    static_edges = cv2.dilate(static_edges, edge_kernel, iterations=1)
    persistent_background_mask = cv2.bitwise_or(static_edges, hot_motion_mask)
    valid_motion_mask = cv2.bitwise_not(persistent_background_mask)
    hot_motion_path = output_dir / "persistent_motion_hot_mask.png"
    static_edge_path = output_dir / "static_background_edge_mask.png"
    suppression_path = output_dir / "background_suppression_mask.png"
    cv2.imwrite(str(hot_motion_path), hot_motion_mask)
    cv2.imwrite(str(static_edge_path), static_edges)
    cv2.imwrite(str(suppression_path), persistent_background_mask)

    reference_centers = read_reference_centers(
        args.reference_detections.resolve(), args.reference_conf
    )
    reference_total = sum(len(items) for items in reference_centers.values())

    two_frame = TwoFrameSignedDiffer(threshold=args.threshold, blur_size=3)
    three_intersection = ThreeFrameSignedDiffer(
        mode="intersection", threshold=args.threshold, blur_size=3
    )
    three_union = ThreeFrameSignedDiffer(
        mode="union", threshold=args.threshold, blur_size=3
    )
    background_differ = StaticBackgroundSignedDiffer(
        background, threshold=args.background_threshold, blur_size=3
    )
    watch_trackers = {
        name: MotionWatchTracker(
            crop_width=args.crop_width,
            crop_height=args.crop_height,
            max_rois=args.max_rois,
            max_ttl=args.watch_ttl,
            min_hits=2,
        )
        for name in (
            "three_frame_union_watch",
            "mog2_background_watch",
            "hybrid_fast_small_watch",
        )
    }
    previous_centers = {name: [] for name in VARIANT_NAMES}
    empty_streaks = {name: 0 for name in VARIANT_NAMES}
    writers = {
        name: open_writer(
            output_dir / f"{name}.mp4",
            metadata["fps"],
            (metadata["width"], metadata["height"]),
        )
        for name in VARIANT_NAMES
    }
    mosaic_writer = open_writer(
        output_dir / "motion_variant_mosaic.mp4",
        metadata["fps"],
        (1920, 720),
    )
    stats = {
        name: {
            "frames_with_event_proposals": 0,
            "frames_with_any_roi": 0,
            "frames_with_watch": 0,
            "event_rois": 0,
            "watch_rois": 0,
            "total_output_rois": 0,
            "reference_centers_covered": 0,
            "maximum_rois_in_frame": 0,
        }
        for name in VARIANT_NAMES
    }
    roi_rows = []
    frame_rows = []
    capture = cv2.VideoCapture(str(video))
    frame_index = 0
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            two_masks = two_frame.detect(frame)
            intersection_masks = three_intersection.detect(frame)
            union_masks = three_union.detect(frame)
            background_masks = background_differ.detect(frame)
            two_masks = tuple(
                cv2.bitwise_and(mask, valid_motion_mask) for mask in two_masks
            )
            intersection_masks = tuple(
                cv2.bitwise_and(mask, valid_motion_mask)
                for mask in intersection_masks
            )
            union_masks = tuple(
                cv2.bitwise_and(mask, valid_motion_mask) for mask in union_masks
            )
            background_masks = tuple(
                cv2.bitwise_and(mask, valid_motion_mask)
                for mask in background_masks
            )
            hybrid_masks = combine_signed_masks(union_masks, background_masks)
            masks_by_variant = {
                "two_frame_signed": two_masks,
                "three_frame_intersection": intersection_masks,
                "three_frame_union_watch": union_masks,
                "mog2_background_watch": background_masks,
                "hybrid_fast_small_watch": hybrid_masks,
            }
            rendered_cells = []
            frame_row = {
                "frame_index": frame_index,
                "timestamp_seconds": frame_index / metadata["fps"],
            }

            for name in VARIANT_NAMES:
                positive, negative = masks_by_variant[name]
                allow_single = name in {
                    "mog2_background_watch",
                    "hybrid_fast_small_watch",
                }
                proposals = select_motion_rois(
                    positive,
                    negative,
                    crop_width=args.crop_width,
                    crop_height=args.crop_height,
                    max_rois=args.max_rois,
                    previous_centers=previous_centers[name],
                    allow_single_polarity=allow_single,
                    source_name=("background" if name == "mog2_background_watch" else "event"),
                    min_score=(2.0 if allow_single else 0.8),
                )
                if proposals:
                    previous_centers[name] = [roi.center for roi in proposals]
                    empty_streaks[name] = 0
                else:
                    empty_streaks[name] += 1
                    if empty_streaks[name] >= args.watch_ttl:
                        previous_centers[name] = []

                if name in watch_trackers:
                    rois = watch_trackers[name].update(
                        proposals, metadata["width"], metadata["height"]
                    )
                else:
                    rois = proposals

                event_roi_count = sum(roi.source != "watch" for roi in rois)
                watch_roi_count = sum(roi.source == "watch" for roi in rois)
                item = stats[name]
                item["frames_with_event_proposals"] += int(bool(proposals))
                item["frames_with_any_roi"] += int(bool(rois))
                item["frames_with_watch"] += int(bool(watch_roi_count))
                item["event_rois"] += event_roi_count
                item["watch_rois"] += watch_roi_count
                item["total_output_rois"] += len(rois)
                item["maximum_rois_in_frame"] = max(
                    item["maximum_rois_in_frame"], len(rois)
                )
                covered = sum(
                    any(covers(roi, point) for roi in rois)
                    for point in reference_centers.get(frame_index, [])
                )
                item["reference_centers_covered"] += covered
                frame_row[f"{name}_event_rois"] = event_roi_count
                frame_row[f"{name}_watch_rois"] = watch_roi_count
                frame_row[f"{name}_reference_covered"] = covered

                for roi_index, roi in enumerate(rois, start=1):
                    roi_rows.append(
                        {
                            "variant": name,
                            "frame_index": frame_index,
                            "timestamp_seconds": frame_index / metadata["fps"],
                            "roi_index": roi_index,
                            "x1": roi.x1,
                            "y1": roi.y1,
                            "x2": roi.x2,
                            "y2": roi.y2,
                            "source": roi.source,
                            "track_id": roi.track_id,
                            "watch_age": roi.watch_age,
                            "score": roi.score,
                            "positive_event_pixels": roi.positive_pixels,
                            "negative_event_pixels": roi.negative_pixels,
                        }
                    )

                annotated = annotate_variant(
                    frame,
                    positive,
                    negative,
                    rois,
                    name,
                    frame_index,
                    metadata["frame_count"],
                )
                writers[name].write(annotated)
                rendered_cells.append(
                    cv2.resize(annotated, (640, 360), interpolation=cv2.INTER_AREA)
                )
            frame_rows.append(frame_row)

            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                blank,
                "red=positive | blue=negative | yellow=event ROI | magenta=WATCH",
                (20, 175),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            rendered_cells.append(blank)
            mosaic = np.vstack(
                [
                    np.hstack(rendered_cells[:3]),
                    np.hstack(rendered_cells[3:6]),
                ]
            )
            mosaic_writer.write(mosaic)

            frame_index += 1
            if frame_index % 100 == 0 or frame_index == metadata["frame_count"]:
                print(
                    f"rendered variants {frame_index}/{metadata['frame_count']} frames",
                    flush=True,
                )
    finally:
        capture.release()
        mosaic_writer.release()
        for writer in writers.values():
            writer.release()

    original_area = metadata["width"] * metadata["height"]
    crop_area = args.crop_width * args.crop_height
    summaries = []
    for name in VARIANT_NAMES:
        item = stats[name]
        summaries.append(
            {
                "variant": name,
                **item,
                "average_rois_per_frame": item["total_output_rois"] / frame_index,
                "average_crop_area_ratio": (
                    item["total_output_rois"] * crop_area / frame_index / original_area
                ),
                "maximum_crop_area_ratio": (
                    item["maximum_rois_in_frame"] * crop_area / original_area
                ),
                "reference_center_coverage": (
                    item["reference_centers_covered"] / reference_total
                    if reference_total
                    else 0.0
                ),
                "output_video": str((output_dir / f"{name}.mp4").resolve()),
            }
        )
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "video_metadata": metadata,
        "processed_frames": frame_index,
        "parameters": {
            "two_and_three_frame_threshold": args.threshold,
            "background_threshold": args.background_threshold,
            "crop_size": [args.crop_width, args.crop_height],
            "maximum_rois_per_frame": args.max_rois,
            "watch_ttl_frames": args.watch_ttl,
            "watch_duration_seconds": args.watch_ttl / metadata["fps"],
            "persistent_motion_hot_pixel_ratio": args.hot_pixel_ratio,
            "static_background_edge_dilate": args.static_edge_dilate,
        },
        "mog2_background_learning_seconds": background_seconds,
        "variant_rendering_seconds": time.perf_counter() - started,
        "mog2_static_background": str(background_path.resolve()),
        "persistent_motion_hot_mask": str(hot_motion_path.resolve()),
        "static_background_edge_mask": str(static_edge_path.resolve()),
        "background_suppression_mask": str(suppression_path.resolve()),
        "reference": {
            "description": (
                "Centers of epoch40 direct-full-frame detections at or above the "
                "reference confidence. This is a coverage proxy, not ground truth."
            ),
            "detections_file": str(args.reference_detections.resolve()),
            "confidence": args.reference_conf,
            "center_count": reference_total,
        },
        "variants": summaries,
        "mosaic_video": str((output_dir / "motion_variant_mosaic.mp4").resolve()),
    }
    write_csv(output_dir / "motion_rois.csv", roi_rows)
    write_csv(output_dir / "frame_summary.csv", frame_rows)
    write_csv(output_dir / "variant_summary.csv", summaries)
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
