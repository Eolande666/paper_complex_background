#!/usr/bin/env python3
"""Evaluate event-guided ROI detection on the labeled synthetic test split.

The candidate generator uses only the current RGB image and its paired clean
static background.  Ground-truth boxes are used solely by the metric stage.
Predictions made on local RGB crops are mapped back to original-image
coordinates before computing the standard YOLO P/R/AP metrics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class


ROOT = Path("/Users/eolande/vscode_project/poisson_image_editing")
DATASET = ROOT / "output/drone_poisson_8800"
BACKGROUNDS = ROOT / "backgrounds/m0_res0_static_11000_segments"
MANIFEST = DATASET / "manifest.json"
OUTPUT = Path("/Users/eolande/vscode_project/paper_complex_background/output/event_roi_test_evaluation")

MODELS = {
    "cecm_yolov8n_epoch40": ROOT
    / "training_runs/yolov8n_drone_mps_8800/weights/epoch40.pt",
    "uav_yolov8x_online": Path(
        "/Users/eolande/vscode_project/paper_complex_background/yolov8_best_contrast.pt"
    ),
}

IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def square_roi(cx: float, cy: float, size: int, width: int, height: int) -> list[int]:
    size = min(size, width, height)
    x1 = max(0, min(width - size, int(round(cx - size / 2))))
    y1 = max(0, min(height - size, int(round(cy - size / 2))))
    return [x1, y1, x1 + size, y1 + size]


def event_rois(image: np.ndarray, background: np.ndarray, roi_size: int = 384) -> list[list[int]]:
    """Locate compact change peaks without consulting any annotation.

    JPEG recompression creates weak global differences.  Subtracting this low
    floor and integrating local event energy retains the inserted drone while
    suppressing isolated compression noise.  Non-overlapping peaks become
    fixed-size crops.  Their summed area is capped below 80% of the source
    frame, preserving the computational intent of ROI inference.
    """
    height, width = image.shape[:2]
    size = min(roi_size, width, height)
    max_rois = max(1, min(4, int(0.80 * width * height / (size * size))))

    difference = cv2.absdiff(image, background).max(axis=2).astype(np.float32)
    event_energy = np.clip(difference - 1.5, 0.0, 30.0)
    heat = cv2.boxFilter(event_energy, -1, (31, 31), normalize=False)

    rois: list[list[int]] = []
    for _ in range(max_rois):
        _, peak, _, location = cv2.minMaxLoc(heat)
        if peak < 20.0:
            break
        cx, cy = location
        rois.append(square_roi(cx, cy, size, width, height))

        # Suppress one crop footprint so that the same event is not sent to
        # YOLO repeatedly.  Nearby polarity fragments remain in one ROI.
        sx1, sx2 = max(0, cx - size // 2), min(width, cx + size // 2)
        sy1, sy2 = max(0, cy - size // 2), min(height, cy + size // 2)
        heat[sy1:sy2, sx1:sx2] = 0

    return rois


def load_targets(label_path: Path, width: int, height: int) -> np.ndarray:
    boxes = []
    for line in label_path.read_text().splitlines():
        cls, xc, yc, bw, bh = map(float, line.split())
        boxes.append(
            [
                (xc - bw / 2) * width,
                (yc - bh / 2) * height,
                (xc + bw / 2) * width,
                (yc + bh / 2) * height,
                cls,
            ]
        )
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 5)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0, None) * np.clip(b[:, 3] - b[:, 1], 0, None)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def global_nms(predictions: np.ndarray, threshold: float = 0.70) -> np.ndarray:
    if not len(predictions):
        return predictions.reshape(0, 6)
    order = np.argsort(-predictions[:, 4])
    keep: list[int] = []
    while len(order):
        current = int(order[0])
        keep.append(current)
        if len(order) == 1:
            break
        overlap = box_iou(predictions[current : current + 1, :4], predictions[order[1:], :4])[0]
        order = order[1:][overlap <= threshold]
    return predictions[keep]


def true_positive_matrix(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    correct = np.zeros((len(predictions), len(IOU_THRESHOLDS)), dtype=bool)
    if not len(predictions) or not len(targets):
        return correct
    iou = box_iou(targets[:, :4], predictions[:, :4])
    class_match = targets[:, 4:5] == predictions[None, :, 5]
    for column, threshold in enumerate(IOU_THRESHOLDS):
        target_idx, pred_idx = np.nonzero((iou >= threshold) & class_match)
        if not len(target_idx):
            continue
        matches = np.column_stack((target_idx, pred_idx, iou[target_idx, pred_idx]))
        matches = matches[np.argsort(-matches[:, 2])]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[np.argsort(-matches[:, 2])]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        correct[matches[:, 1].astype(int), column] = True
    return correct


def synchronize_mps() -> None:
    if hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def evaluate(model_name: str, weights: Path, items: list[dict], limit: int | None) -> dict:
    model = YOLO(str(weights))
    # Match Ultralytics' validator timing convention by excluding one-time
    # graph compilation and model warm-up from the reported FPS.
    model.predict(
        np.zeros((384, 384, 3), dtype=np.uint8),
        device="mps",
        imgsz=640,
        conf=0.001,
        iou=0.70,
        max_det=300,
        verbose=False,
    )
    synchronize_mps()
    all_tp, all_conf, all_pred_cls, all_target_cls = [], [], [], []
    event_seconds = 0.0
    model_seconds = 0.0
    roi_count = 0
    roi_area_ratio = []
    target_covered = 0
    target_count = 0

    selected = items[:limit] if limit else items
    for index, item in enumerate(selected, 1):
        image_path = DATASET / "images/test" / f"{item['name']}.jpg"
        label_path = DATASET / "labels/test" / f"{item['name']}.txt"
        background_path = BACKGROUNDS / item["background"]
        image = cv2.imread(str(image_path))
        background = cv2.imread(str(background_path))
        if image is None or background is None or image.shape != background.shape:
            raise RuntimeError(f"invalid paired image: {image_path} / {background_path}")
        height, width = image.shape[:2]
        targets = load_targets(label_path, width, height)
        all_target_cls.append(targets[:, 4])
        target_count += len(targets)

        started = time.perf_counter()
        rois = event_rois(image, background)
        event_seconds += time.perf_counter() - started
        roi_count += len(rois)
        roi_area_ratio.append(
            sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in rois) / (width * height)
        )
        for target in targets[:, :4]:
            coverage = []
            target_area = max(1.0, (target[2] - target[0]) * (target[3] - target[1]))
            for roi in rois:
                x1 = max(target[0], roi[0])
                y1 = max(target[1], roi[1])
                x2 = min(target[2], roi[2])
                y2 = min(target[3], roi[3])
                coverage.append(max(0.0, x2 - x1) * max(0.0, y2 - y1) / target_area)
            target_covered += bool(coverage and max(coverage) >= 0.95)

        mapped = []
        if rois:
            crops = [image[y1:y2, x1:x2] for x1, y1, x2, y2 in rois]
            synchronize_mps()
            started = time.perf_counter()
            results = model.predict(
                crops,
                device="mps",
                imgsz=640,
                conf=0.001,
                iou=0.70,
                max_det=300,
                verbose=False,
            )
            synchronize_mps()
            model_seconds += time.perf_counter() - started
            for roi, result in zip(rois, results):
                if result.boxes is None or not len(result.boxes):
                    continue
                xyxy = result.boxes.xyxy.detach().cpu().numpy()
                conf = result.boxes.conf.detach().cpu().numpy()
                cls = result.boxes.cls.detach().cpu().numpy()
                xyxy[:, [0, 2]] += roi[0]
                xyxy[:, [1, 3]] += roi[1]
                mapped.append(np.column_stack((xyxy, conf, cls)))
        predictions = global_nms(np.concatenate(mapped) if mapped else np.zeros((0, 6), np.float32))
        all_tp.append(true_positive_matrix(predictions, targets))
        all_conf.append(predictions[:, 4])
        all_pred_cls.append(predictions[:, 5])

        if index % 100 == 0 or index == len(selected):
            print(f"{model_name}: {index}/{len(selected)}", flush=True)

    tp = np.concatenate(all_tp, axis=0)
    conf = np.concatenate(all_conf, axis=0)
    pred_cls = np.concatenate(all_pred_cls, axis=0)
    target_cls = np.concatenate(all_target_cls, axis=0)
    stats = ap_per_class(tp, conf, pred_cls, target_cls, names={0: "drone"})
    precision, recall, ap = stats[2], stats[3], stats[5]
    pipeline_seconds = event_seconds + model_seconds
    return {
        "model": model_name,
        "weights": str(weights),
        "device": "mps",
        "images": len(selected),
        "targets": int(target_count),
        "imgsz": 640,
        "confidence_for_ap": 0.001,
        "iou_thresholds": IOU_THRESHOLDS.tolist(),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "mAP50": float(ap[:, 0].mean()),
        "mAP50-95": float(ap.mean()),
        "event_roi_count": int(roi_count),
        "mean_rois_per_image": float(roi_count / len(selected)),
        "mean_sum_roi_area_ratio": float(np.mean(roi_area_ratio)),
        "target_roi_coverage_at_95pct": float(target_covered / max(1, target_count)),
        "event_extraction_seconds": event_seconds,
        "model_seconds": model_seconds,
        "pipeline_fps_excluding_disk_io": float(len(selected) / pipeline_seconds),
        "fps_definition": "source images / (event ROI extraction + MPS model inference and postprocess seconds); disk I/O excluded",
        "roi_method": "paired static-background absolute difference; local event-energy peaks; 384x384 crops; summed crop area <80% of source image",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", *MODELS], default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; refusing to evaluate on CPU")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    items = [item for item in manifest["items"] if item["split"] == "test"]
    chosen = MODELS if args.model == "all" else {args.model: MODELS[args.model]}
    for name, weights in chosen.items():
        metrics = evaluate(name, weights, items, args.limit)
        path = OUTPUT / f"{name}.json"
        path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
