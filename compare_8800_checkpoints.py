#!/usr/bin/env python3
"""Evaluate and summarize selected 8,800-image YOLO checkpoints on the reviewed video."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import torch

from evaluate_reviewed_video import OUTPUT, evaluate_model


PROJECT = Path(__file__).resolve().parent
WEIGHTS_DIR = (
    PROJECT.parent
    / "poisson_image_editing"
    / "training_runs"
    / "yolov8n_drone_mps_8800"
    / "weights"
)
DEFAULT_EPOCHS = (35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs",
        default=",".join(map(str, DEFAULT_EPOCHS)),
        help="Comma-separated checkpoint filename epochs.",
    )
    parser.add_argument(
        "--evaluate-from",
        type=int,
        default=50,
        help="Only run inference for checkpoints at or above this filename epoch.",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def result_directory(output: Path, epoch: int) -> Path | None:
    candidates = (
        output / f"cecm_yolov8n_epoch{epoch}_checkpoint",
        output / f"cecm_yolov8n_epoch{epoch}_checkpoint_rerun",
        output / f"cecm_yolov8n_epoch{epoch}",
    )
    return next((path for path in candidates if (path / "metrics.json").is_file()), None)


def f1(precision: float, recall: float) -> float:
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def summarize(output: Path, epochs: tuple[int, ...]) -> None:
    rows: list[dict] = []
    for epoch in epochs:
        result_dir = result_directory(output, epoch)
        if result_dir is None:
            continue
        metrics = json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))
        for mode in ("full", "event_roi"):
            item = metrics.get(mode)
            if not item:
                continue
            fixed = item["fixed_confidence_0p25"]
            rows.append(
                {
                    "checkpoint_file": f"epoch{epoch}.pt",
                    "stored_epoch_zero_based": epoch,
                    "completed_training_epoch": epoch + 1,
                    "mode": mode,
                    "precision_at_max_f1": item["precision"],
                    "recall_at_max_f1": item["recall"],
                    "f1_at_max_f1": f1(item["precision"], item["recall"]),
                    "mAP50": item["mAP50"],
                    "mAP50-95": item["mAP50-95"],
                    "tp_at_conf_0p25_iou_0p5": fixed["true_positives_at_iou_0p5"],
                    "fp_at_conf_0p25_iou_0p5": fixed["false_positives_at_iou_0p5"],
                    "fn_at_conf_0p25_iou_0p5": fixed["false_negatives_at_iou_0p5"],
                    "precision_at_conf_0p25": fixed["precision"],
                    "recall_at_conf_0p25": fixed["recall"],
                    "metrics_source": str((result_dir / "metrics.json").resolve()),
                }
            )

    summary_dir = output / "checkpoint_comparison_8800"
    summary_dir.mkdir(parents=True, exist_ok=True)
    csv_path = summary_dir / "epoch35_to95_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    roi_rows = [row for row in rows if row["mode"] == "event_roi"]
    full_rows = [row for row in rows if row["mode"] == "full"]
    report = {
        "selection_rule": "Primary: event_roi mAP50-95; secondary: event_roi mAP50, recall, precision. FPS excluded.",
        "checkpoint_naming_note": "Ultralytics epochN.pt stores zero-based epoch N and therefore represents N+1 completed epochs.",
        "evaluated_checkpoint_files": sorted({row["checkpoint_file"] for row in rows}),
        "best_event_roi_by_mAP50-95": max(roi_rows, key=lambda row: row["mAP50-95"]),
        "best_full_by_mAP50-95": max(full_rows, key=lambda row: row["mAP50-95"]),
        "rows": rows,
    }
    (summary_dir / "epoch35_to95_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    epochs = tuple(int(item.strip()) for item in args.epochs.split(",") if item.strip())
    output = args.output.resolve()
    for epoch in epochs:
        if epoch < args.evaluate_from:
            continue
        weights = WEIGHTS_DIR / f"epoch{epoch}.pt"
        name = f"cecm_yolov8n_epoch{epoch}_checkpoint"
        result_dir = output / name
        combined = result_dir / "metrics.json"
        if combined.is_file():
            existing = json.loads(combined.read_text(encoding="utf-8"))
            if "full" in existing and "event_roi" in existing:
                print(f"Skipping completed {name}", flush=True)
                continue
        evaluate_model(name, weights, ["full", "event_roi"], output)
        gc.collect()
        if hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    summarize(output, epochs)


if __name__ == "__main__":
    main()
