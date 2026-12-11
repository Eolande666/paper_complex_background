#!/usr/bin/env python3
"""Build the paper comparison tables including RT-DETR-R18 rows.

Table 1 (tiny / COCO-small equivalent, event-ROI emphasis) and Table 2
(overall whole-image vs event-ROI) follow the paper protocol exactly:

- P/R/F1 reported at the max-F1 point of the PR curve (AP computed from
  confidence 0.001), R0.25 and negative-frame false-alarm rate at conf 0.25.
- Tiny/Small buckets use d_eq = sqrt(w*h)/6 on the 3840x2160 frame
  (Tiny <16, Small 16-32, COCO-small equivalent <32).
- Existing SA-YOLOv8n / UAV-YOLOv8x numbers are recomputed with the paper's
  own evaluation code from their saved prediction CSVs (never edited).

Outputs (results/rtdetr_r18_real_video/metrics/):
  comparison_table1_tiny.csv   -- Target Group / Detector / P / R / F1 / mAP50 / mAP50:95 / R0.25 / FAR
  comparison_table2_overall.csv -- Detector / Detection Mode / P / R / mAP50 / mAP50:95
  bucket_metrics_rtdetr_r18.json -- full bucket metrics for the R18 rows
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from evaluate_reviewed_video import load_ground_truth
from evaluate_small_targets import (
    FRAME_COUNT,
    MODEL_RESULTS,
    SIZE_BUCKETS,
    evaluate_subset,
    load_predictions,
)

PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
EVALUATION_ROOT = PROJECT / "output/final_results/metrics/reviewed_video_evaluation"
RESULTS_DIR = Path("/Users/eolande/vscode_project/rtdetr_r18_drone_experiment/results/rtdetr_r18_real_video")
METRICS_DIR = RESULTS_DIR / "metrics"

R18_DIR = EVALUATION_ROOT / "rtdetr_r18_public_drone"
MODEL_ROWS = {
    **MODEL_RESULTS,  # CECM-YOLOv8n epoch45, UAV-YOLOv8x contrast (Table 1 tiny/small uses epoch45)
    "RT-DETR-R18": R18_DIR,
}

# The paper's overall Table 2 uses the epoch40 SA-YOLOv8n checkpoint
# (paper text: ROI P/R/mAP50/mAP50:95 = 0.844/0.624/0.596/0.255),
# while Table 1 (tiny/small) uses epoch45. Both are the paper's own numbers.
OVERALL_ROWS = {
    "SA-YOLOv8n": EVALUATION_ROOT / "cecm_yolov8n_epoch40",
    "UAV-YOLOv8x": EVALUATION_ROOT / "uav_yolov8x_online",
    "RT-DETR-R18": R18_DIR,
}

# Paper detector naming used in the comparison tables
TABLE_NAME = {
    "CECM-YOLOv8n epoch45": "SA-YOLOv8n",
    "UAV-YOLOv8x contrast": "UAV-YOLOv8x",
    "RT-DETR-R18": "RT-DETR-R18",
}


def bucket_rows() -> list[dict]:
    targets_by_frame = load_ground_truth()
    rows: list[dict] = []
    for model_name, result_dir in MODEL_ROWS.items():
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
    return rows


def sanity_check_counts() -> dict:
    """Verify the GT size distribution matches the paper (135/32/35)."""
    targets_by_frame = load_ground_truth()
    from evaluate_small_targets import target_in_bucket

    counts = {}
    for bucket, bounds in SIZE_BUCKETS.items():
        counts[bucket] = sum(
            len(t) for t in targets_by_frame.values() if target_in_bucket(t, bounds)
        )
    assert counts["tiny_<16px"] == 135, counts
    assert counts["small_16-32px"] == 32, counts
    assert counts["coco_small_<32px"] == 167, counts
    assert counts["non_small_>=32px"] == 35, counts
    assert counts["all_sizes"] == 202, counts
    assert sum(len(t) for t in targets_by_frame.values()) == 202
    assert FRAME_COUNT == 763
    return counts


def overall_rows() -> list[dict]:
    """Table 2 rows: P/R at max-F1 plus mAP from each model's saved metrics."""
    rows = []
    for detector_name, result_dir in OVERALL_ROWS.items():
        for mode, mode_label in (("full", "whole image"), ("event_roi", "event ROI")):
            metrics_path = result_dir / f"{mode}_metrics.json"
            if not metrics_path.is_file():
                rows.append(
                    {
                        "Detector": detector_name,
                        "Detection Mode": mode_label,
                        "Precision": "",
                        "Recall": "",
                        "mAP50": "",
                        "mAP50:95": "",
                    }
                )
                continue
            metrics = json.loads(metrics_path.read_text())
            rows.append(
                {
                    "Detector": detector_name,
                    "Detection Mode": mode_label,
                    "Precision": round(metrics["precision"], 4),
                    "Recall": round(metrics["recall"], 4),
                    "mAP50": round(metrics["mAP50"], 4),
                    "mAP50:95": round(metrics["mAP50-95"], 4),
                }
            )
    order = {
        ("SA-YOLOv8n", "whole image"): 0,
        ("SA-YOLOv8n", "event ROI"): 1,
        ("UAV-YOLOv8x", "whole image"): 2,
        ("UAV-YOLOv8x", "event ROI"): 3,
        ("RT-DETR-R18", "whole image"): 4,
        ("RT-DETR-R18", "event ROI"): 5,
    }
    rows.sort(key=lambda r: order.get((r["Detector"], r["Detection Mode"]), 99))
    return rows


def write_table1(rows: list[dict]) -> None:
    groups = [("Tiny", "tiny_<16px"), ("COCO-small", "coco_small_<32px")]
    detectors = ["SA-YOLOv8n", "UAV-YOLOv8x", "RT-DETR-R18"]
    with (METRICS_DIR / "comparison_table1_tiny.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "Target Group", "Detector", "Precision", "Recall", "F1",
                "mAP50", "mAP50:95", "R0.25", "FAR",
            ],
        )
        writer.writeheader()
        for group_name, bucket in groups:
            for detector in detectors:
                row = next(
                    r for r in rows
                    if r["size_bucket"] == bucket
                    and r["mode"] == "event_roi"
                    and TABLE_NAME[r["model"]] == detector
                )
                writer.writerow(
                    {
                        "Target Group": group_name,
                        "Detector": detector,
                        "Precision": round(row["precision_at_max_f1"], 4),
                        "Recall": round(row["recall_at_max_f1"], 4),
                        "F1": round(row["f1_at_max_f1"], 4),
                        "mAP50": round(row["mAP50"], 4),
                        "mAP50:95": round(row["mAP50-95"], 4),
                        "R0.25": round(row["recall_at_conf_0p25"], 4),
                        "FAR": round(row["negative_frame_false_alarm_rate"], 4),
                    }
                )
    print("wrote comparison_table1_tiny.csv")


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    counts = sanity_check_counts()
    print("GT sanity check:", counts)

    rows = bucket_rows()
    (METRICS_DIR / "bucket_metrics_all_models.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False)
    )
    write_table1(rows)

    overall = overall_rows()
    with (METRICS_DIR / "comparison_table2_overall.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Detector", "Detection Mode", "Precision", "Recall", "mAP50", "mAP50:95"]
        )
        writer.writeheader()
        writer.writerows(overall)
    print("wrote comparison_table2_overall.csv")
    for row in overall:
        print(" ", row)


if __name__ == "__main__":
    main()
