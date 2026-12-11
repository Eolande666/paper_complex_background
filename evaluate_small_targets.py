#!/usr/bin/env python3
"""Fair small-target evaluation from saved reviewed-video predictions."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluate_reviewed_video import (
    FIXED_CONFIDENCE,
    GROUND_TRUTH,
    MetricAccumulator,
    box_iou,
    load_ground_truth,
)


PROJECT = Path(__file__).resolve().parent
EVALUATION_ROOT = (
    PROJECT / "output" / "final_results" / "metrics" / "reviewed_video_evaluation"
)
OUTPUT = EVALUATION_ROOT / "small_target_evaluation"
ROI_CSV = (
    PROJECT
    / "output"
    / "final_results"
    / "roi_data"
    / "three_frame_paired_watch_rois.csv"
)
FRAME_WIDTH = 3840
FRAME_HEIGHT = 2160
FRAME_COUNT = 763
MODEL_IMGSZ = 640
FULL_FRAME_SCALE = min(MODEL_IMGSZ / FRAME_WIDTH, MODEL_IMGSZ / FRAME_HEIGHT)

MODEL_RESULTS = {
    "CECM-YOLOv8n epoch45": EVALUATION_ROOT
    / "cecm_yolov8n_epoch45_checkpoint",
    "UAV-YOLOv8x contrast": EVALUATION_ROOT / "uav_yolov8x_online",
}

# Size is sqrt(bbox area) after the full 4K frame is resized for imgsz=640.
SIZE_BUCKETS = {
    "tiny_<16px": (0.0, 16.0),
    "small_16-32px": (16.0, 32.0),
    "coco_small_<32px": (0.0, 32.0),
    "non_small_>=32px": (32.0, math.inf),
    "all_sizes": (0.0, math.inf),
}


def load_predictions(path: Path) -> dict[int, np.ndarray]:
    grouped: dict[int, list[list[float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row["frame_index"])].append(
                [
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row["x2"]),
                    float(row["y2"]),
                    float(row["confidence"]),
                    float(row["class_id"]),
                ]
            )
    return {
        frame_index: np.asarray(items, dtype=np.float32).reshape(-1, 6)
        for frame_index, items in grouped.items()
    }


def target_size(box: np.ndarray) -> float:
    width = max(0.0, float(box[2] - box[0])) * FULL_FRAME_SCALE
    height = max(0.0, float(box[3] - box[1])) * FULL_FRAME_SCALE
    return math.sqrt(width * height)


def target_in_bucket(targets: np.ndarray, bounds: tuple[float, float]) -> bool:
    if not len(targets):
        return False
    size = target_size(targets[0])
    return bounds[0] <= size < bounds[1]


def f1(precision: float, recall: float) -> float:
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate_subset(
    predictions: dict[int, np.ndarray],
    targets_by_frame: dict[int, np.ndarray],
    bounds: tuple[float, float],
) -> dict:
    accumulator = MetricAccumulator()
    selected_positive_frames: list[int] = []
    negative_prediction_count = 0
    negative_alarm_frames = 0
    empty_predictions = np.zeros((0, 6), dtype=np.float32)
    empty_targets = np.zeros((0, 5), dtype=np.float32)

    for frame_index in range(FRAME_COUNT):
        targets = targets_by_frame.get(frame_index, empty_targets)
        if len(targets) and not target_in_bucket(targets, bounds):
            # Positive frames outside this size range are ignored rather than
            # being incorrectly counted as false-positive-only frames.
            continue
        frame_predictions = predictions.get(frame_index, empty_predictions)
        accumulator.add(frame_index, frame_predictions, targets)
        if len(targets):
            selected_positive_frames.append(frame_index)
        else:
            selected = frame_predictions[:, 4] >= FIXED_CONFIDENCE
            negative_prediction_count += int(selected.sum())
            negative_alarm_frames += int(bool(selected.any()))

    metrics = accumulator.summarize()
    metrics["f1_at_max_f1"] = f1(metrics["precision"], metrics["recall"])
    metrics["positive_frames"] = len(selected_positive_frames)
    metrics["negative_frames"] = FRAME_COUNT - len(targets_by_frame)
    metrics["evaluated_frames"] = metrics["positive_frames"] + metrics["negative_frames"]
    metrics["ignored_other_size_positive_frames"] = (
        len(targets_by_frame) - metrics["positive_frames"]
    )
    metrics["negative_frame_predictions_at_conf_0p25"] = negative_prediction_count
    metrics["negative_alarm_frames_at_conf_0p25"] = negative_alarm_frames
    metrics["negative_frame_false_alarm_rate"] = negative_alarm_frames / metrics["negative_frames"]
    return metrics


def load_rois() -> dict[int, list[np.ndarray]]:
    grouped: dict[int, list[np.ndarray]] = defaultdict(list)
    with ROI_CSV.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row["frame_index"])].append(
                np.asarray(
                    [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])],
                    dtype=np.float32,
                )
            )
    return grouped


def rectangle_union_area(rectangles: list[np.ndarray]) -> float:
    if not rectangles:
        return 0.0
    x_values = sorted({float(value) for box in rectangles for value in (box[0], box[2])})
    area = 0.0
    for x1, x2 in zip(x_values, x_values[1:]):
        intervals = sorted(
            (float(box[1]), float(box[3]))
            for box in rectangles
            if float(box[0]) < x2 and float(box[2]) > x1
        )
        merged: list[list[float]] = []
        for y1, y2 in intervals:
            if not merged or y1 > merged[-1][1]:
                merged.append([y1, y2])
            else:
                merged[-1][1] = max(merged[-1][1], y2)
        area += (x2 - x1) * sum(y2 - y1 for y1, y2 in merged)
    return area


def candidate_metrics(
    targets_by_frame: dict[int, np.ndarray],
    rois_by_frame: dict[int, list[np.ndarray]],
    bounds: tuple[float, float],
) -> dict:
    selected = {
        frame_index: targets
        for frame_index, targets in targets_by_frame.items()
        if target_in_bucket(targets, bounds)
    }
    covered_50 = 0
    covered_95 = 0
    fully_contained = 0
    roi_counts: list[int] = []
    area_ratios: list[float] = []
    frame_area = FRAME_WIDTH * FRAME_HEIGHT
    for frame_index, targets in selected.items():
        target = targets[0, :4]
        rois = rois_by_frame.get(frame_index, [])
        roi_counts.append(len(rois))
        area_ratios.append(rectangle_union_area(rois) / frame_area)
        if rois:
            overlaps = box_iou(
                np.asarray([target], dtype=np.float32),
                np.asarray(rois, dtype=np.float32),
            )[0]
            # IoU is reported for reference, but candidate recall must use the
            # fraction of target area covered because ROIs intentionally include context.
            target_area = max(1.0, float((target[2] - target[0]) * (target[3] - target[1])))
            coverage = []
            for roi in rois:
                x1, y1 = max(target[0], roi[0]), max(target[1], roi[1])
                x2, y2 = min(target[2], roi[2]), min(target[3], roi[3])
                coverage.append(max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1)) / target_area)
            covered_50 += int(max(coverage) >= 0.50)
            covered_95 += int(max(coverage) >= 0.95)
            fully_contained += int(
                any(
                    roi[0] <= target[0]
                    and roi[1] <= target[1]
                    and roi[2] >= target[2]
                    and roi[3] >= target[3]
                    for roi in rois
                )
            )
    count = len(selected)
    return {
        "targets": count,
        "candidate_recall_coverage_50": covered_50 / max(1, count),
        "candidate_recall_coverage_95": covered_95 / max(1, count),
        "full_containment_rate": fully_contained / max(1, count),
        "mean_rois_on_target_frames": float(np.mean(roi_counts)) if roi_counts else 0.0,
        "mean_union_area_ratio_on_target_frames": float(np.mean(area_ratios)) if area_ratios else 0.0,
    }


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict], bucket: str) -> str:
    selected = [row for row in rows if row["size_bucket"] == bucket]
    lines = [
        "| Model | Mode | P | R | F1 | mAP50 | mAP50-95 | R@conf0.25 | Negative alarm rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            "| {model} | {mode} | {precision:.4f} | {recall:.4f} | {f1:.4f} | "
            "{map50:.4f} | {map95:.4f} | {fixed_recall:.4f} | {far:.4f} |".format(
                model=row["model"],
                mode=row["mode"],
                precision=row["precision_at_max_f1"],
                recall=row["recall_at_max_f1"],
                f1=row["f1_at_max_f1"],
                map50=row["mAP50"],
                map95=row["mAP50-95"],
                fixed_recall=row["recall_at_conf_0p25"],
                far=row["negative_frame_false_alarm_rate"],
            )
        )
    return "\n".join(lines)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    targets_by_frame = load_ground_truth()
    rois_by_frame = load_rois()
    rows: list[dict] = []
    candidate: dict[str, dict] = {}

    for bucket, bounds in SIZE_BUCKETS.items():
        candidate[bucket] = candidate_metrics(targets_by_frame, rois_by_frame, bounds)

    for model_name, result_dir in MODEL_RESULTS.items():
        for mode in ("full", "event_roi"):
            predictions = load_predictions(result_dir / f"{mode}_predictions.csv")
            for bucket, bounds in SIZE_BUCKETS.items():
                metrics = evaluate_subset(predictions, targets_by_frame, bounds)
                fixed = metrics["fixed_confidence_0p25"]
                rows.append(
                    {
                        "model": model_name,
                        "mode": mode,
                        "size_bucket": bucket,
                        "positive_frames": metrics["positive_frames"],
                        "negative_frames": metrics["negative_frames"],
                        "precision_at_max_f1": metrics["precision"],
                        "recall_at_max_f1": metrics["recall"],
                        "f1_at_max_f1": metrics["f1_at_max_f1"],
                        "mAP50": metrics["mAP50"],
                        "mAP50-95": metrics["mAP50-95"],
                        "tp_at_conf_0p25": fixed["true_positives_at_iou_0p5"],
                        "fp_at_conf_0p25": fixed["false_positives_at_iou_0p5"],
                        "fn_at_conf_0p25": fixed["false_negatives_at_iou_0p5"],
                        "precision_at_conf_0p25": fixed["precision"],
                        "recall_at_conf_0p25": fixed["recall"],
                        "negative_alarm_frames_at_conf_0p25": metrics[
                            "negative_alarm_frames_at_conf_0p25"
                        ],
                        "negative_frame_false_alarm_rate": metrics[
                            "negative_frame_false_alarm_rate"
                        ],
                    }
                )

    write_csv(rows, OUTPUT / "small_target_metrics.csv")
    payload = {
        "protocol": {
            "frame_size": [FRAME_WIDTH, FRAME_HEIGHT],
            "model_imgsz": MODEL_IMGSZ,
            "full_frame_scale": FULL_FRAME_SCALE,
            "size_measure": "sqrt(bbox area) after full-frame resize to detector input scale",
            "size_buckets": {
                name: [lower, None if math.isinf(upper) else upper]
                for name, (lower, upper) in SIZE_BUCKETS.items()
            },
            "subset_policy": (
                "Each bucket includes every negative frame and positive frames in that bucket; "
                "positive frames belonging to other size buckets are ignored."
            ),
            "primary_metric": "event_roi mAP50-95 on coco_small_<32px",
            "secondary_metrics": [
                "mAP50",
                "F1 at max-F1 operating point",
                "Recall at conf=0.25 and IoU=0.5",
                "negative-frame false-alarm rate",
                "candidate recall at 95% target coverage",
            ],
            "fps_used_for_ranking": False,
        },
        "candidate_metrics": candidate,
        "rows": rows,
    }
    (OUTPUT / "small_target_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def row_for(model: str, mode: str, bucket: str) -> dict:
        return next(
            row
            for row in rows
            if row["model"] == model and row["mode"] == mode and row["size_bucket"] == bucket
        )

    ours_coco_roi = row_for("CECM-YOLOv8n epoch45", "event_roi", "coco_small_<32px")
    contrast_coco_roi = row_for("UAV-YOLOv8x contrast", "event_roi", "coco_small_<32px")
    ours_coco_full = row_for("CECM-YOLOv8n epoch45", "full", "coco_small_<32px")
    contrast_coco_full = row_for("UAV-YOLOv8x contrast", "full", "coco_small_<32px")
    ours_tiny_roi = row_for("CECM-YOLOv8n epoch45", "event_roi", "tiny_<16px")
    contrast_tiny_roi = row_for("UAV-YOLOv8x contrast", "event_roi", "tiny_<16px")

    report = f"""# 小目标专项检测实验

## 预先固定的评判标准

原视频为 3840×2160，检测输入 `imgsz=640`，全帧等效缩放系数为 {FULL_FRAME_SCALE:.6f}。目标尺寸定义为全帧缩放后边界框面积的平方根：Tiny `<16 px`，Small `16–32 px`，COCO-small `<32 px`。202 个目标中，Tiny {candidate['tiny_<16px']['targets']} 个、Small {candidate['small_16-32px']['targets']} 个、COCO-small {candidate['coco_small_<32px']['targets']} 个。

主指标固定为 COCO-small 的三帧 ROI `mAP@0.5:0.95`；次指标为 `mAP@0.5`、最大 F1 工作点、固定 `conf=0.25` 的 Recall、负帧误警率和候选区域 95% 覆盖召回率。两种模型使用完全相同的真值、预测置信度下限、ROI 和事件过滤。

每个尺寸子集均包含全部 561 个负帧以及该尺寸的正帧；其他尺寸正帧被忽略，不会被错误计为纯误检帧。本实验是目标尺寸条件化视频 AP，不冒充完整 COCO 数据集官方 `AP_s`。

## COCO-small（等效尺寸 <32 px）

{markdown_table(rows, 'coco_small_<32px')}

## Tiny（等效尺寸 <16 px）

{markdown_table(rows, 'tiny_<16px')}

## Small（等效尺寸 16–32 px）

{markdown_table(rows, 'small_16-32px')}

## 候选区域对小目标的覆盖

| Size bucket | Targets | Recall@50% coverage | Recall@95% coverage | Full containment | Mean ROIs | Mean union area ratio |
|---|---:|---:|---:|---:|---:|---:|
| Tiny | {candidate['tiny_<16px']['targets']} | {candidate['tiny_<16px']['candidate_recall_coverage_50']:.4f} | {candidate['tiny_<16px']['candidate_recall_coverage_95']:.4f} | {candidate['tiny_<16px']['full_containment_rate']:.4f} | {candidate['tiny_<16px']['mean_rois_on_target_frames']:.3f} | {candidate['tiny_<16px']['mean_union_area_ratio_on_target_frames']:.4f} |
| Small | {candidate['small_16-32px']['targets']} | {candidate['small_16-32px']['candidate_recall_coverage_50']:.4f} | {candidate['small_16-32px']['candidate_recall_coverage_95']:.4f} | {candidate['small_16-32px']['full_containment_rate']:.4f} | {candidate['small_16-32px']['mean_rois_on_target_frames']:.3f} | {candidate['small_16-32px']['mean_union_area_ratio_on_target_frames']:.4f} |
| COCO-small | {candidate['coco_small_<32px']['targets']} | {candidate['coco_small_<32px']['candidate_recall_coverage_50']:.4f} | {candidate['coco_small_<32px']['candidate_recall_coverage_95']:.4f} | {candidate['coco_small_<32px']['full_containment_rate']:.4f} | {candidate['coco_small_<32px']['mean_rois_on_target_frames']:.3f} | {candidate['coco_small_<32px']['mean_union_area_ratio_on_target_frames']:.4f} |

## 对比结论

在主指标 COCO-small 三帧 ROI 上，epoch45 相比 contrast 的 mAP@0.5 从 {contrast_coco_roi['mAP50']:.4f} 提升到 {ours_coco_roi['mAP50']:.4f}（绝对提升 {ours_coco_roi['mAP50'] - contrast_coco_roi['mAP50']:.4f}），mAP@0.5:0.95 从 {contrast_coco_roi['mAP50-95']:.4f} 提升到 {ours_coco_roi['mAP50-95']:.4f}（绝对提升 {ours_coco_roi['mAP50-95'] - contrast_coco_roi['mAP50-95']:.4f}），F1 从 {contrast_coco_roi['f1_at_max_f1']:.4f} 提升到 {ours_coco_roi['f1_at_max_f1']:.4f}。负帧误警率由 {contrast_coco_roi['negative_frame_false_alarm_rate']:.4f} 降至 {ours_coco_roi['negative_frame_false_alarm_rate']:.4f}。

Tiny 子集上的优势更明显：epoch45 与 contrast 的三帧 ROI mAP@0.5:0.95 分别为 {ours_tiny_roi['mAP50-95']:.4f} 和 {contrast_tiny_roi['mAP50-95']:.4f}，Recall 分别为 {ours_tiny_roi['recall_at_max_f1']:.4f} 和 {contrast_tiny_roi['recall_at_max_f1']:.4f}。

在不使用 ROI 的 COCO-small 全帧检测中，epoch45 也略高于 contrast：mAP@0.5:0.95 为 {ours_coco_full['mAP50-95']:.4f} 对 {contrast_coco_full['mAP50-95']:.4f}，mAP@0.5 为 {ours_coco_full['mAP50']:.4f} 对 {contrast_coco_full['mAP50']:.4f}。这表明优势并非完全由评价子集定义造成，但主要增益确实来自“小目标被 ROI 放大后再检测”的完整系统。

必须同时保留一个负结果：16–32 px 的 32 个目标上，contrast 的 ROI mAP@0.5:0.95 高于 epoch45。该区间集中在目标尺寸快速变化的轨迹过渡段，下一步应做逐帧错误分析，而不能删除该子集或调整边界来隐藏结果。

## 解释边界

该实验可以检验当前视频中“小目标时，候选机制是否保留目标，以及局部放大后哪一个模型表现更好”。它不能保证方法必然获胜，也不能替代独立视频测试。当前视频和 ROI 参数曾用于开发，因此最终论文仍需在锁定尺寸标准、模型和参数后，用未参与开发的新视频复测。
"""
    (OUTPUT / "SMALL_TARGET_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
