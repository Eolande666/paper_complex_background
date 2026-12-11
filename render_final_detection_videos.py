#!/usr/bin/env python3
"""Render the four final video-detection cases from reviewed predictions."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import cv2


PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
VIDEO = PROJECT / "input/recording_20260513_dianwangshipai.avi"
EVALUATION = PROJECT / "output/reviewed_video_evaluation"
OUTPUT = PROJECT / "output/final_results"
CONFIDENCE = 0.25

CASES = {
    "01_cecm_yolov8n_epoch40_full_conf025.mp4": (
        EVALUATION / "cecm_yolov8n_epoch40/full_predictions.csv",
        "CECM-YOLOv8n epoch40 | full original RGB frame | conf >= 0.25",
        (0, 215, 255),
    ),
    "02_cecm_yolov8n_epoch40_threeframe_roi_conf025.mp4": (
        EVALUATION / "cecm_yolov8n_epoch40/event_roi_predictions.csv",
        "CECM-YOLOv8n epoch40 | three-frame event ROI on original RGB | conf >= 0.25",
        (0, 255, 0),
    ),
    "03_online_yolov8x_full_conf025.mp4": (
        EVALUATION / "uav_yolov8x_online/full_predictions.csv",
        "UAV-YOLOv8x online | full original RGB frame | conf >= 0.25",
        (255, 180, 0),
    ),
    "04_online_yolov8x_threeframe_roi_conf025.mp4": (
        EVALUATION / "uav_yolov8x_online/event_roi_predictions.csv",
        "UAV-YOLOv8x online | three-frame event ROI on original RGB | conf >= 0.25",
        (255, 0, 255),
    ),
}


def load_predictions(path: Path) -> dict[int, list[tuple[int, int, int, int, float]]]:
    predictions: dict[int, list[tuple[int, int, int, int, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            confidence = float(row["confidence"])
            if confidence < CONFIDENCE:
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
    OUTPUT.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {VIDEO}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    loaded = {
        name: (load_predictions(csv_path), title, color)
        for name, (csv_path, title, color) in CASES.items()
    }
    writers = {
        name: cv2.VideoWriter(str(OUTPUT / name), fourcc, fps, (width, height))
        for name in CASES
    }
    if not all(writer.isOpened() for writer in writers.values()):
        raise RuntimeError("failed to create one or more output videos")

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
                label = f"drone {confidence:.2f}"
                label_y = max(40, y1 - 12)
                cv2.putText(
                    frame,
                    label,
                    (x1, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.15,
                    color,
                    3,
                    cv2.LINE_AA,
                )
            cv2.rectangle(frame, (0, 0), (min(width - 1, 2100), 74), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"{title} | frame {frame_index}/762",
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
        raise RuntimeError(f"expected 763 frames, rendered {frame_index}")
    print(f"done: {frame_index} frames x {len(CASES)} videos", flush=True)


if __name__ == "__main__":
    main()
