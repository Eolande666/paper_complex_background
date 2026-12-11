#!/usr/bin/env python3
"""Model complexity and latency benchmark for RT-DETR-R18 (drone, 640x640).

Reports Parameters, GFLOPs, checkpoint file size, and MPS inference
latency/FPS at batch 1 with 50 warmup + 300 timed runs (torch.mps.synchronize
around each run so async execution does not bias the latency).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from rtdetr_r18_detector import OFFICIAL_CODE, RTDETRR18Detector

RESULTS = Path("/Users/eolande/vscode_project/rtdetr_r18_drone_experiment/results/rtdetr_r18_real_video/metrics")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="/Users/eolande/vscode_project/rtdetr_r18_drone_experiment/runs/rtdetr_r18_public_drone/checkpoints/best.pth")
    args = parser.parse_args()
    weights = Path(args.weights)

    detector = RTDETRR18Detector(str(weights))
    model = detector.model
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    image = torch.rand(1, 3, 640, 640, device=detector.device)
    model.eval()
    with torch.no_grad():
        model(image)  # warm graph

    try:
        from thop import profile

        flops, _ = profile(model, inputs=(image,), verbose=False)
        gflops = float(flops) / 1e9
    except Exception as exc:  # thop unavailable or incompatible: estimate from 0
        print(f"thop unavailable ({exc}); GFLOPs left empty")
        gflops = float("nan")

    # latency: batch 1, 640x640, 50 warmup + 300 timed runs
    timings = []
    for _ in range(50):
        with torch.no_grad():
            model(image)
    torch.mps.synchronize()
    for _ in range(300):
        torch.mps.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            model(image)
        torch.mps.synchronize()
        timings.append(time.perf_counter() - started)
    median_ms = statistics.median(timings) * 1000.0
    mean_ms = statistics.mean(timings) * 1000.0

    report = {
        "model": "RT-DETR-R18 (drone, single class)",
        "checkpoint": str(weights),
        "checkpoint_size_mb": round(weights.stat().st_size / 1e6, 2),
        "parameters": params,
        "trainable_parameters": trainable,
        "gflops_640x640": round(gflops, 3),
        "device": "mps (Apple M5)",
        "input": "1x3x640x640 float32 [0,1]",
        "warmup_runs": 50,
        "timed_runs": 300,
        "latency_ms_mean": round(mean_ms, 3),
        "latency_ms_median": round(median_ms, 3),
        "fps_mean": round(1000.0 / mean_ms, 2),
        "fps_median": round(1000.0 / median_ms, 2),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    import json

    (RESULTS / "rtdetr_r18_complexity.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
