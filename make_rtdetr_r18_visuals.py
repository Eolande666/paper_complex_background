#!/usr/bin/env python3
"""Visualizations for the RT-DETR-R18 comparison on the real video.

- TP / FP / FN crops for whole-image and event-ROI modes
- tiny / small bucket crops (event-ROI mode, the primary mode)
- negative-frame false-alarm crops
- 4-way comparison figure (GT / SA-YOLOv8n / UAV-YOLOv8x / RT-DETR-R18)
  on the paper's Figure frames (tiny: 81, 120, 150; small: 34, 40, 197)
  using each model's event-ROI predictions at conf >= 0.25.

All outputs go to results/rtdetr_r18_real_video/.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
VIDEO = PROJECT / "input/recording_20260513_dianwangshipai.avi"
GT_PATH = PROJECT / "annotations/original_video_ground_truth/annotations.csv"
EVALUATION_ROOT = PROJECT / "output/final_results/metrics/reviewed_video_evaluation"
RESULTS = Path("/Users/eolande/vscode_project/rtdetr_r18_drone_experiment/results/rtdetr_r18_real_video")

R18_DIR = EVALUATION_ROOT / "rtdetr_r18_public_drone"
SA_DIR = EVALUATION_ROOT / "cecm_yolov8n_epoch45_checkpoint"
UAV_DIR = EVALUATION_ROOT / "uav_yolov8x_online"

CONF = 0.25
IOU_TP = 0.5
FULL_FRAME_SCALE = 640.0 / 3840.0

TINY_FRAMES = [81, 120, 150]
SMALL_FRAMES = [34, 40, 197]

COLORS = {
    "GT": (0, 255, 0),
    "SA-YOLOv8n": (255, 255, 0),
    "UAV-YOLOv8x": (0, 165, 255),
    "RT-DETR-R18": (255, 0, 255),
}


def load_gt() -> dict[int, list[np.ndarray]]:
    grouped: dict[int, list[np.ndarray]] = defaultdict(list)
    with GT_PATH.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row["frame_index"])].append(
                np.asarray([float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])])
            )
    return grouped


def load_predictions(path: Path) -> dict[int, np.ndarray]:
    grouped: dict[int, list[list[float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if float(row["confidence"]) < CONF:
                continue
            grouped[int(row["frame_index"])].append(
                [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]), float(row["confidence"])]
            )
    return {k: np.asarray(v, dtype=np.float32) for k, v in grouped.items()}


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None)
    inter = inter[..., 0] * inter[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match_pairs(preds: np.ndarray, gts: np.ndarray) -> tuple[list[int], list[int], list[int]]:
    overlaps = iou_matrix(preds[:, :4], gts)
    matches = [(overlaps[i, j], i, j) for i in range(len(preds)) for j in range(len(gts)) if overlaps[i, j] >= IOU_TP]
    matches.sort(reverse=True)
    matched_pred, matched_gt = set(), set()
    pairs = []
    for _ov, i, j in matches:
        if i not in matched_pred and j not in matched_gt:
            matched_pred.add(i)
            matched_gt.add(j)
            pairs.append((i, j))
    tp_pred = [i for i, _j in pairs]
    tp_gt = [j for _i, j in pairs]
    fp_pred = [i for i in range(len(preds)) if i not in matched_pred]
    fn_gt = [j for j in range(len(gts)) if j not in matched_gt]
    return tp_pred, fp_pred, fn_gt


def save_crop(frame: np.ndarray, box: np.ndarray, out_path: Path, context: float = 2.0, upscale: int = 3) -> None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cx1 = max(0, int(x1 - bw * (context - 1) / 2))
    cy1 = max(0, int(y1 - bh * (context - 1) / 2))
    cx2 = min(width, int(x2 + bw * (context - 1) / 2))
    cy2 = min(height, int(y2 + bh * (context - 1) / 2))
    crop = frame[cy1:cy2, cx1:cx2]
    if upscale > 1 and crop.size:
        crop = cv2.resize(crop, (crop.shape[1] * upscale, crop.shape[0] * upscale), interpolation=cv2.INTER_CUBIC)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), crop)


def gt_size(box: np.ndarray) -> float:
    return math.sqrt(max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))) * FULL_FRAME_SCALE


def classify_crops(mode: str, pred_dir: Path) -> None:
    gts = load_gt()
    csv_name = f"{'full' if mode == 'whole_image' else mode}_predictions.csv"
    preds = load_predictions(pred_dir / csv_name)
    base = RESULTS / mode
    capture = cv2.VideoCapture(str(VIDEO))
    frame_cache: dict[int, np.ndarray] = {}
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_cache[frame_index] = frame
        frame_index += 1
    capture.release()

    stats = {"tp": 0, "fp": 0, "fn": 0, "negative_alarm_frames": 0, "negative_predictions": 0}
    tiny_dirs = RESULTS / "tiny"
    small_dirs = RESULTS / "small"
    for frame_index, frame in frame_cache.items():
        frame_preds = preds.get(frame_index, np.zeros((0, 5), np.float32))
        frame_gts = gts.get(frame_index, [])
        if len(frame_gts):
            tp_p, fp_p, fn_g = match_pairs(frame_preds, np.asarray([g for g in frame_gts], np.float32))
            for i in tp_p:
                stats["tp"] += 1
                box = frame_preds[i][:4]
                save_crop(frame, box, base / "tp" / f"f{frame_index:03d}_{int(box[0])}_{int(box[1])}.jpg")
                size = gt_size(box)
                bucket = tiny_dirs if size < 16 else small_dirs if size < 32 else None
                if bucket is not None:
                    save_crop(frame, box, bucket / "tp" / f"f{frame_index:03d}.jpg")
            for i in fp_p:
                stats["fp"] += 1
                box = frame_preds[i][:4]
                save_crop(frame, box, base / "fp" / f"f{frame_index:03d}_{int(box[0])}_{int(box[1])}.jpg")
            for j in fn_g:
                stats["fn"] += 1
                box = frame_gts[j]
                save_crop(frame, box, base / "fn" / f"f{frame_index:03d}_{int(box[0])}_{int(box[1])}.jpg")
                size = gt_size(box)
                bucket = tiny_dirs if size < 16 else small_dirs if size < 32 else None
                if bucket is not None:
                    save_crop(frame, box, bucket / "fn" / f"f{frame_index:03d}.jpg")
        elif len(frame_preds):
            stats["negative_alarm_frames"] += 1
            stats["negative_predictions"] += len(frame_preds)
            for i in range(len(frame_preds)):
                box = frame_preds[i][:4]
                save_crop(frame, box, RESULTS / "negative_frames" / mode / f"f{frame_index:03d}_{int(box[0])}_{int(box[1])}.jpg")
    print(f"{mode}: {stats}")


def draw_panel(frame: np.ndarray, boxes: list[tuple[np.ndarray, str]], title: str, zoom: bool) -> np.ndarray:
    panel = frame.copy()
    panel = cv2.resize(panel, (960, 540), interpolation=cv2.INTER_AREA)
    scale_x, scale_y = 960.0 / frame.shape[1], 540.0 / frame.shape[0]
    for box, label in boxes:
        x1, y1, x2, y2 = [int(round(v * s)) for v, s in zip(box, [scale_x, scale_y, scale_x, scale_y])]
        cv2.rectangle(panel, (x1, y1), (x2, y2), COLORS[label], 2)
        cv2.putText(panel, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[label], 1, cv2.LINE_AA)
    if zoom and boxes:
        box, _label = boxes[0]
        x1, y1, x2, y2 = [int(v) for v in box]
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        cx1, cy1 = max(0, x1 - bw * 3), max(0, y1 - bh * 3)
        cx2, cy2 = min(frame.shape[1], x2 + bw * 3), min(frame.shape[0], y2 + bh * 3)
        zoom_crop = frame[cy1:cy2, cx1:cx2]
        zoom_crop = cv2.resize(zoom_crop, (360, 360), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(zoom_crop, (5, 5), (354, 354), (255, 255, 255), 2)
        for b2, label2 in boxes:
            zx1, zy1, zx2, zy2 = [int(v) for v in b2]
            rx1, ry1 = int((zx1 - cx1) * 360 / (cx2 - cx1)), int((zy1 - cy1) * 360 / (cy2 - cy1))
            rx2, ry2 = int((zx2 - cx1) * 360 / (cx2 - cx1)), int((zy2 - cy1) * 360 / (cy2 - cy1))
            cv2.rectangle(zoom_crop, (rx1, ry1), (rx2, ry2), COLORS[label2], 2)
            cv2.putText(zoom_crop, label2, (rx1 + 4, max(12, ry1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[label2], 1, cv2.LINE_AA)
        panel[540 - 370 : 540 - 10, 960 - 370 : 960 - 10] = zoom_crop
    cv2.putText(panel, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(panel, (0, 0), (959, 26), (0, 0, 0), -1)
    cv2.putText(panel, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def comparison_figure(frames: list[int], name: str) -> None:
    gts = load_gt()
    model_preds = {
        "SA-YOLOv8n": load_predictions(SA_DIR / "event_roi_predictions.csv"),
        "UAV-YOLOv8x": load_predictions(UAV_DIR / "event_roi_predictions.csv"),
        "RT-DETR-R18": load_predictions(R18_DIR / "event_roi_predictions.csv"),
    }
    capture = cv2.VideoCapture(str(VIDEO))
    all_frames = {}
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        all_frames[index] = frame
        index += 1
    capture.release()

    rows = []
    for frame_index in frames:
        frame = all_frames[frame_index]
        rows.append(
            [
                draw_panel(frame, [(g, "GT") for g in gts.get(frame_index, [])], f"frame {frame_index} GT", zoom=True),
                draw_panel(frame, [(p[:4], "SA-YOLOv8n") for p in model_preds["SA-YOLOv8n"].get(frame_index, [])], f"frame {frame_index} SA-YOLOv8n", zoom=True),
                draw_panel(frame, [(p[:4], "UAV-YOLOv8x") for p in model_preds["UAV-YOLOv8x"].get(frame_index, [])], f"frame {frame_index} UAV-YOLOv8x", zoom=True),
                draw_panel(frame, [(p[:4], "RT-DETR-R18") for p in model_preds["RT-DETR-R18"].get(frame_index, [])], f"frame {frame_index} RT-DETR-R18", zoom=True),
            ]
        )
    montage = np.vstack([np.hstack(r) for r in rows])
    out = RESULTS / "figures" / f"fig_{name}_4way_comparison.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), montage, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"wrote {out}")


def main() -> None:
    for mode in ("whole_image", "event_roi"):
        classify_crops(mode, R18_DIR)
    comparison_figure(TINY_FRAMES, "tiny")
    comparison_figure(SMALL_FRAMES, "small")


if __name__ == "__main__":
    main()
