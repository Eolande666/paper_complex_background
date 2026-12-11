#!/usr/bin/env python3
"""Render full-frame and event-ROI detections from one reviewed evaluation."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2


PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
VIDEO = PROJECT / "input/recording_20260513_dianwangshipai.avi"
DEFAULT_EVALUATION = (
    PROJECT
    / "output/final_results/metrics/reviewed_video_evaluation"
    / "yolov8n_reviewed_2500_best"
)
DEFAULT_OUTPUT = PROJECT / "output/final_results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prefix", default="05_yolov8n_reviewed_2500_best")
    parser.add_argument(
        "--roi-prefix",
        help="Optional filename prefix for the ROI video; useful when numbering outputs.",
    )
    parser.add_argument("--title", default="Reviewed-2500 YOLOv8n best")
    parser.add_argument("--confidence", type=float, default=0.25)
    return parser.parse_args()


def load_predictions(
    path: Path, confidence_threshold: float
) -> dict[int, list[tuple[int, int, int, int, float]]]:
    predictions: dict[int, list[tuple[int, int, int, int, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            confidence = float(row["confidence"])
            if confidence < confidence_threshold:
                continue
            predictions[int(row["frame_index"])].append(
                (
                    round(float(row["x1"])),
                    round(float(row["y1"])),
                    round(float(row["x2"])),
                    round(float(row["y2"])),
                    confidence,
                )
            )
    return predictions


def main() -> None:
    args = parse_args()
    evaluation = args.evaluation.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    roi_prefix = args.roi_prefix or f"06_{args.prefix.removeprefix('05_')}"
    cases = {
        f"{args.prefix}_full_conf025.mp4": (
            evaluation / "full_predictions.csv",
            f"{args.title} | full original RGB",
            (0, 215, 255),
        ),
        f"{roi_prefix}_threeframe_roi_conf025.mp4": (
            evaluation / "event_roi_predictions.csv",
            f"{args.title} | three-frame event ROI on original RGB",
            (0, 255, 0),
        ),
    }
    for csv_path, _title, _color in cases.values():
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)

    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open {VIDEO}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    loaded = {
        name: (load_predictions(csv_path, args.confidence), title, color)
        for name, (csv_path, title, color) in cases.items()
    }
    writers = {
        name: cv2.VideoWriter(str(output / name), fourcc, fps, (width, height))
        for name in cases
    }
    if not all(writer.isOpened() for writer in writers.values()):
        raise RuntimeError("Failed to create one or more output videos.")

    frame_index = 0
    while True:
        ok, source = capture.read()
        if not ok:
            break
        for name, (predictions, title, color) in loaded.items():
            frame = source.copy()
            for x1, y1, x2, y2, confidence in predictions.get(frame_index, []):
                x1 = max(0, min(width - 1, x1))
                y1 = max(0, min(height - 1, y1))
                x2 = max(0, min(width - 1, x2))
                y2 = max(0, min(height - 1, y2))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 5)
                cv2.putText(
                    frame,
                    f"drone {confidence:.2f}",
                    (x1, max(40, y1 - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.15,
                    color,
                    3,
                    cv2.LINE_AA,
                )
            cv2.rectangle(frame, (0, 0), (min(width - 1, 2300), 74), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"{title} | conf >= {args.confidence:.2f} | frame {frame_index}/762",
                (18, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.15,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )
            writers[name].write(frame)
        frame_index += 1
        if frame_index % 100 == 0:
            print(f"rendered {frame_index}/763", flush=True)

    capture.release()
    for writer in writers.values():
        writer.release()
    if frame_index != 763:
        raise RuntimeError(f"Expected 763 frames, rendered {frame_index}.")
    print(f"done: {frame_index} frames x {len(cases)} videos", flush=True)


if __name__ == "__main__":
    main()
