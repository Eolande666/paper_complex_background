#!/usr/bin/env python3
"""Add short-term predicted watch ROIs to optimized three-frame proposals."""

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
from motion_event_variants import MotionRoi, MotionWatchTracker, ThreeFrameSignedDiffer


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_DIR / "input" / "recording_20260513_dianwangshipai.avi"
DEFAULT_SOURCE_DIR = PROJECT_DIR / "output" / "motion_event_variants_optimized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--watch-ttl", type=int, default=6)
    return parser.parse_args()


def read_proposals(path: Path) -> dict[int, list[MotionRoi]]:
    grouped: dict[int, list[MotionRoi]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["variant"] != "three_frame_intersection":
                continue
            grouped[int(row["frame_index"])].append(
                MotionRoi(
                    x1=int(row["x1"]),
                    y1=int(row["y1"]),
                    x2=int(row["x2"]),
                    y2=int(row["y2"]),
                    score=float(row["score"]),
                    source="three_frame_intersection",
                    positive_pixels=int(row["positive_event_pixels"]),
                    negative_pixels=int(row["negative_event_pixels"]),
                )
            )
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
    metadata = get_video_metadata(video)
    proposals_by_frame = read_proposals(source_dir / "motion_rois.csv")
    suppression_mask = cv2.imread(
        str(source_dir / "background_suppression_mask.png"), cv2.IMREAD_GRAYSCALE
    )
    if suppression_mask is None:
        raise FileNotFoundError(source_dir / "background_suppression_mask.png")
    valid_motion_mask = cv2.bitwise_not(suppression_mask)
    differ = ThreeFrameSignedDiffer(mode="intersection", threshold=12, blur_size=3)
    tracker = MotionWatchTracker(
        crop_width=640,
        crop_height=640,
        max_rois=4,
        max_ttl=args.watch_ttl,
        min_hits=3,
        min_watch_speed=3.0,
    )
    output_video = source_dir / "three_frame_intersection_watch.mp4"
    writer = open_writer(
        output_video,
        metadata["fps"],
        (metadata["width"], metadata["height"]),
    )
    capture = cv2.VideoCapture(str(video))
    roi_rows = []
    frame_rows = []
    frame_index = 0
    total_event = 0
    total_watch = 0
    frames_with_watch = 0
    frames_with_any = 0
    started = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            positive, negative = differ.detect(frame)
            positive = cv2.bitwise_and(positive, valid_motion_mask)
            negative = cv2.bitwise_and(negative, valid_motion_mask)
            proposals = proposals_by_frame.get(frame_index, [])
            rois = tracker.update(proposals, metadata["width"], metadata["height"])
            event_count = sum(roi.source != "watch" for roi in rois)
            watch_count = sum(roi.source == "watch" for roi in rois)
            total_event += event_count
            total_watch += watch_count
            frames_with_watch += int(bool(watch_count))
            frames_with_any += int(bool(rois))
            frame_rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": frame_index / metadata["fps"],
                    "event_rois": event_count,
                    "watch_rois": watch_count,
                    "total_rois": len(rois),
                }
            )
            for roi_index, roi in enumerate(rois, start=1):
                roi_rows.append(
                    {
                        "variant": "three_frame_intersection_watch",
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

            overlay = np.zeros_like(frame)
            overlay[positive > 0] = (0, 0, 255)
            overlay[negative > 0] = (255, 0, 0)
            annotated = cv2.addWeighted(frame, 1.0, overlay, 0.48, 0)
            for roi in rois:
                is_watch = roi.source == "watch"
                color = (255, 0, 255) if is_watch else (0, 255, 255)
                cv2.rectangle(
                    annotated, (roi.x1, roi.y1), (roi.x2, roi.y2), color, 5
                )
                label = (
                    f"WATCH id={roi.track_id} age={roi.watch_age}"
                    if is_watch
                    else f"3-frame event id={roi.track_id}"
                )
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
            cv2.rectangle(annotated, (16, 16), (1500, 86), (0, 0, 0), -1)
            cv2.putText(
                annotated,
                f"three_frame_intersection_watch | frame {frame_index + 1}/{metadata['frame_count']} | "
                f"event={event_count} watch={watch_count}",
                (32, 63),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.05,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(annotated)
            frame_index += 1
            if frame_index % 100 == 0 or frame_index == metadata["frame_count"]:
                print(f"rendered intersection-watch {frame_index}/{metadata['frame_count']}", flush=True)
    finally:
        capture.release()
        writer.release()

    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "video": str(video),
        "processed_frames": frame_index,
        "variant": "three_frame_intersection_watch",
        "event_rois": total_event,
        "watch_rois": total_watch,
        "frames_with_watch": frames_with_watch,
        "frames_with_any_roi": frames_with_any,
        "average_rois_per_frame": (total_event + total_watch) / frame_index,
        "watch_ttl_frames": args.watch_ttl,
        "watch_duration_seconds": args.watch_ttl / metadata["fps"],
        "minimum_watch_track_hits": 3,
        "minimum_watch_speed_pixels_per_frame": 3.0,
        "wall_seconds": time.perf_counter() - started,
        "output_video": str(output_video.resolve()),
        "roi_csv": str(
            (source_dir / "three_frame_intersection_watch_rois.csv").resolve()
        ),
    }
    write_csv(source_dir / "three_frame_intersection_watch_rois.csv", roi_rows)
    write_csv(source_dir / "three_frame_intersection_watch_frames.csv", frame_rows)
    (source_dir / "three_frame_intersection_watch_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
