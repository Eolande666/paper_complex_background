#!/usr/bin/env python3
"""Create editable YOLO pre-annotations for the original drone video.

The source is the strongest continuous event-supported trajectory from the
existing epoch-40 run (track 1).  Raw YOLO boxes are kept unless a nearby,
well-bounded negative-event envelope provides a credible full-object box.
Short missing intervals are linearly interpolated.  These are PRE-LABELS and
must be reviewed before they are used as ground truth for model evaluation.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2


PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
VIDEO = PROJECT / "input/recording_20260513_dianwangshipai.avi"
DETECTIONS = PROJECT / "output/epoch40_three_frame_negative_aligned_yolo/detections.csv"
OUTPUT = PROJECT / "annotations/original_video_prelabels"
TRACK_ID = 1


@dataclass
class Annotation:
    frame_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    source: str
    needs_review: bool


def clip_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, ...]:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(width - 1), x1))
    y1 = max(0.0, min(float(height - 1), y1))
    x2 = max(x1 + 1.0, min(float(width), x2))
    y2 = max(y1 + 1.0, min(float(height), y2))
    return x1, y1, x2, y2


def choose_box(row: dict[str, str], width: int, height: int) -> tuple[tuple[float, ...], str, bool]:
    raw = tuple(float(row[key]) for key in ("raw_x1", "raw_y1", "raw_x2", "raw_y2"))
    neg = tuple(float(row[key]) for key in ("negative_x1", "negative_y1", "negative_x2", "negative_y2"))
    rw, rh = raw[2] - raw[0], raw[3] - raw[1]
    nw, nh = neg[2] - neg[0], neg[3] - neg[1]
    rcx, rcy = (raw[0] + raw[2]) / 2, (raw[1] + raw[3]) / 2
    ncx, ncy = (neg[0] + neg[2]) / 2, (neg[1] + neg[3]) / 2
    distance = math.hypot(rcx - ncx, rcy - ncy)
    area_ratio = (nw * nh) / max(1.0, rw * rh)
    credible_negative = (
        nw > 0
        and nh > 0
        and distance <= max(160.0, 3.0 * math.hypot(rw, rh))
        and 0.60 <= nw / max(1.0, rw) <= 5.50
        and 0.60 <= nh / max(1.0, rh) <= 4.00
        and area_ratio <= 16.0
    )
    if credible_negative:
        # The dark drone's current location is represented by negative events.
        # Union with the semantic detector box so the object body cannot be lost.
        box = (
            min(raw[0], neg[0]),
            min(raw[1], neg[1]),
            max(raw[2], neg[2]),
            max(raw[3], neg[3]),
        )
        source = "raw_yolo_plus_negative_event"
    else:
        box = raw
        source = "raw_yolo"

    # A small margin avoids cutting off rotor tips without turning the target
    # into the large event-search ROI used during detection.
    x1, y1, x2, y2 = box
    margin_x = max(3.0, 0.04 * (x2 - x1))
    margin_y = max(3.0, 0.04 * (y2 - y1))
    box = clip_box((x1 - margin_x, y1 - margin_y, x2 + margin_x, y2 + margin_y), width, height)
    confidence = float(row["confidence"])
    # Every model-assisted label must be confirmed by a person before it is
    # treated as ground truth, even when confidence and event support are high.
    needs_review = True
    return box, source, needs_review


def interpolate(first: Annotation, second: Annotation, frame_index: int) -> Annotation:
    ratio = (frame_index - first.frame_index) / (second.frame_index - first.frame_index)
    coords = [
        getattr(first, name) + ratio * (getattr(second, name) - getattr(first, name))
        for name in ("x1", "y1", "x2", "y2")
    ]
    return Annotation(
        frame_index=frame_index,
        x1=coords[0],
        y1=coords[1],
        x2=coords[2],
        y2=coords[3],
        confidence=min(first.confidence, second.confidence),
        source="short_gap_interpolation",
        needs_review=True,
    )


def write_labels(annotations: dict[int, Annotation], frame_count: int, width: int, height: int) -> None:
    labels = OUTPUT / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    for frame_index in range(frame_count):
        path = labels / f"frame_{frame_index:06d}.txt"
        item = annotations.get(frame_index)
        if item is None:
            path.write_text("")
            continue
        xc = ((item.x1 + item.x2) / 2) / width
        yc = ((item.y1 + item.y2) / 2) / height
        bw = (item.x2 - item.x1) / width
        bh = (item.y2 - item.y1) / height
        path.write_text(f"0 {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}\n")


def write_csv(annotations: dict[int, Annotation]) -> None:
    path = OUTPUT / "annotations.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(asdict(next(iter(annotations.values()))))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for frame_index in sorted(annotations):
            writer.writerow(asdict(annotations[frame_index]))


def render_review_video(annotations: dict[int, Annotation], width: int, height: int, fps: float) -> Path:
    review_width = 1920
    review_height = round(height * review_width / width)
    output_path = OUTPUT / "prelabels_review_1080p.mp4"
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (review_width, review_height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not open review video writer")
    capture = cv2.VideoCapture(str(VIDEO))
    frame_index = 0
    scale = review_width / width
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.resize(frame, (review_width, review_height), interpolation=cv2.INTER_AREA)
        item = annotations.get(frame_index)
        if item is not None:
            color = (0, 165, 255) if item.needs_review else (0, 255, 0)
            p1 = (round(item.x1 * scale), round(item.y1 * scale))
            p2 = (round(item.x2 * scale), round(item.y2 * scale))
            cv2.rectangle(frame, p1, p2, color, 3)
            cv2.putText(
                frame,
                f"PRELABEL drone {item.source}",
                (p1[0], max(30, p1[1] - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
                cv2.LINE_AA,
            )
        cv2.putText(
            frame,
            f"frame {frame_index} / PRELABELS - manual review required",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)
        frame_index += 1
    capture.release()
    writer.release()
    return output_path


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(VIDEO))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()

    rows = list(csv.DictReader(DETECTIONS.open(encoding="utf-8")))
    selected: dict[int, dict[str, str]] = {}
    for row in rows:
        if int(row["track_id"]) != TRACK_ID:
            continue
        frame_index = int(row["frame_index"])
        if frame_index not in selected or float(row["confidence"]) > float(selected[frame_index]["confidence"]):
            selected[frame_index] = row

    annotations: dict[int, Annotation] = {}
    for frame_index, row in selected.items():
        box, source, needs_review = choose_box(row, width, height)
        annotations[frame_index] = Annotation(
            frame_index=frame_index,
            x1=box[0],
            y1=box[1],
            x2=box[2],
            y2=box[3],
            confidence=float(row["confidence"]),
            source=source,
            needs_review=needs_review,
        )

    known_frames = sorted(annotations)
    for first_index, second_index in zip(known_frames, known_frames[1:]):
        if second_index - first_index > 3:
            continue
        for frame_index in range(first_index + 1, second_index):
            annotations[frame_index] = interpolate(
                annotations[first_index], annotations[second_index], frame_index
            )

    write_labels(annotations, frame_count, width, height)
    write_csv(annotations)
    review_video = render_review_video(annotations, width, height, fps)
    summary = {
        "status": "PRELABELS_NOT_GROUND_TRUTH",
        "video": str(VIDEO),
        "source_detections": str(DETECTIONS),
        "selected_event_track_id": TRACK_ID,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "annotated_frames": len(annotations),
        "negative_frames": frame_count - len(annotations),
        "first_annotated_frame": min(annotations),
        "last_annotated_frame": max(annotations),
        "needs_review_frames": sum(item.needs_review for item in annotations.values()),
        "review_video": str(review_video),
        "label_directory": str(OUTPUT / "labels"),
        "warning": "Do not evaluate epoch40 or related event pipelines against these labels until every frame has been manually reviewed.",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
