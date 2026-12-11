#!/usr/bin/env python3
"""RT-DETR-R18 inference wrapper matching the existing YOLO evaluation input protocol.

The paper's video evaluation feeds frames to `model.predict(frame, device='mps',
imgsz=640, conf=0.001, iou=0.45, classes=[0], max_det=300)` with ultralytics
preprocessing (letterbox to 640 with centered gray padding, RGB, /255). This
wrapper reproduces that exact preprocessing for the official RT-DETR-R18
checkpoint so the whole-image and event-ROI pipelines are identical except for
the detector itself.

Usage:
    detector = RTDETRR18Detector('runs/rtdetr_r18_public_drone/checkpoints/best.pth')
    detections = detector.predict(frame_bgr)   # np.ndarray HxWx3 BGR -> list of (x1, y1, x2, y2, conf, cls)
    detections = detector.predict_batch([frame, crop1, crop2])
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

OFFICIAL_CODE = Path("/Users/eolande/vscode_project/rtdetr_r18_drone_experiment/rtdetr_pytorch")
sys.path.insert(0, str(OFFICIAL_CODE))

from src.core import YAMLConfig  # noqa: E402
from src.misc import dist  # noqa: E402
from src.solver import DetSolver  # noqa: E402

BASE_CONFIG = OFFICIAL_CODE / "configs" / "rtdetr" / "rtdetr_r18vd_drone.yml"

IMGSZ = 640
CONF = 0.001
IOU = 0.45
MAX_DET = 300
PAD_VALUE = 114  # ultralytics letterbox gray


class RTDETRR18Detector:
    def __init__(self, checkpoint: str | Path, device: str = "mps"):
        dist.init_distributed()
        cfg = YAMLConfig(str(BASE_CONFIG), resume=str(checkpoint), use_amp=False)
        solver = DetSolver(cfg)
        solver.eval()  # builds model + dataloaders, loads resume state
        model = solver.model
        self.model = model.module if hasattr(model, "module") else model
        self.model.eval()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.postprocessor = solver.postprocessor
        print(f"RTDETRR18Detector loaded from {checkpoint} ({sum(p.numel() for p in self.model.parameters())/1e6:.2f}M params)", flush=True)
        # MPS quirk: the first forward after loading can return a corrupted
        # query dimension (observed 82 instead of 300); warm up with dummy
        # inputs so real frames always see a warmed graph.
        with torch.no_grad():
            dummy = torch.zeros(2, 3, IMGSZ, IMGSZ, device=self.device)
            for _ in range(3):
                self.model(dummy)
        torch.mps.synchronize()

    @staticmethod
    def letterbox(frame: np.ndarray) -> tuple[torch.Tensor, float, int, int]:
        """ultralytics-style letterbox: aspect-preserving resize to 640 with centered gray padding."""
        height, width = frame.shape[:2]
        scale = min(IMGSZ / width, IMGSZ / height)
        new_w = max(round(width * scale), 1)
        new_h = max(round(height * scale), 1)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        pad_w = IMGSZ - new_w
        pad_h = IMGSZ - new_h
        top = pad_h // 2
        left = pad_w // 2
        canvas = np.full((IMGSZ, IMGSZ, 3), PAD_VALUE, dtype=np.uint8)
        canvas[top : top + new_h, left : left + new_w] = resized
        return canvas, scale, left, top

    @staticmethod
    def invert_box(box: np.ndarray, scale: float, left: int, top: int) -> np.ndarray:
        box = box.copy()
        box[:, [0, 2]] = (box[:, [0, 2]] - left) / scale
        box[:, [1, 3]] = (box[:, [1, 3]] - top) / scale
        return box

    def _preprocess(self, frames: list[np.ndarray]) -> torch.Tensor:
        tensors = []
        for frame in frames:
            canvas, _scale, _left, _top = self.letterbox(frame)
            rgb = canvas[:, :, ::-1]  # BGR -> RGB
            tensor = torch.from_numpy(np.ascontiguousarray(rgb)).float() / 255.0
            tensors.append(tensor.permute(2, 0, 1))
        return torch.stack(tensors).to(self.device)

    def _postprocess(self, outputs: dict, metas: list[tuple[float, int, int]]) -> list[np.ndarray]:
        """Deterministic replication of the official RTDETRPostProcessor logic.

        Runs entirely on CPU: torch.topk on MPS intermittently returns
        inconsistent output shapes (observed 82 vs 300 queries), so the same
        math (sigmoid, top-k queries, cxcywh->xyxy, canvas scaling) is done
        with CPU tensors. Boxes come out in canvas coordinates; the letterbox
        transform is inverted per source frame below.
        """
        logits = outputs["pred_logits"].detach().cpu()  # (B, 300, 1)
        boxes = outputs["pred_boxes"].detach().cpu()  # (B, 300, 4) cxcywh, input coords
        scores = torch.sigmoid(logits).flatten(1)  # (B, 300)
        top_scores, top_index = torch.topk(scores, MAX_DET, dim=-1)
        query_index = top_index // 1  # num_classes == 1
        top_boxes = torch.gather(
            boxes, 1, query_index.unsqueeze(-1).repeat(1, 1, 4)
        )
        xyxy = torchvision.ops.box_convert(top_boxes, in_fmt="cxcywh", out_fmt="xyxy") * IMGSZ
        labels = torch.zeros_like(top_index, dtype=torch.int64)  # single class: drone

        all_detections: list[np.ndarray] = []
        for (scale, left, top, _frame_h, _frame_w), lab, box, sco in zip(
            metas, labels.numpy(), xyxy.numpy(), top_scores.numpy()
        ):
            keep = sco >= CONF
            lab, box, sco = lab[keep], box[keep], sco[keep]
            if len(box):
                box = self.invert_box(box, scale, left, top)
                keep = self._nms(box, sco)
                lab, box, sco = lab[keep], box[keep], sco[keep]
                order = np.argsort(-sco)[:MAX_DET]
                det = np.column_stack([box[order], sco[order], lab[order]]).astype(np.float32)
            else:
                det = np.zeros((0, 6), dtype=np.float32)
            all_detections.append(det)
        return all_detections

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """Greedy NMS; returns a boolean mask with the SAME length as the input."""
        count = len(boxes)
        if not count:
            return np.zeros(0, dtype=bool)
        x1, y1, x2, y2 = boxes.T
        areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        order = np.argsort(-scores)
        keep = []
        while len(order):
            current = order[0]
            keep.append(current)
            if len(order) == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(x1[current], x1[rest])
            yy1 = np.maximum(y1[current], y1[rest])
            xx2 = np.minimum(x2[current], x2[rest])
            yy2 = np.minimum(y2[current], y2[rest])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            iou = inter / (areas[current] + areas[rest] - inter + 1e-9)
            order = rest[iou < IOU]
        mask = np.zeros(count, dtype=bool)
        mask[keep] = True
        return mask

    @torch.no_grad()
    def predict(self, frame: np.ndarray) -> list[tuple[int, int, int, int, float, int]]:
        return self.predict_batch([frame])[0]

    @torch.no_grad()
    def predict_batch(self, frames: list[np.ndarray]) -> list[list[tuple[int, int, int, int, float, int]]]:
        if not frames:
            return []
        metas = []
        prepared = []
        for frame in frames:
            canvas, scale, left, top = self.letterbox(frame)
            metas.append((scale, left, top, frame.shape[0], frame.shape[1]))
            prepared.append(canvas)
        images = self._preprocess(prepared)
        outputs = self.model(images)
        if outputs["pred_logits"].shape[1] != MAX_DET:  # MPS first-call quirk guard
            outputs = self.model(images)
        detections = self._postprocess(outputs, metas)
        return [
            [(round(float(x1)), round(float(y1)), round(float(x2)), round(float(y2)), float(c), int(l))
             for x1, y1, x2, y2, c, l in det]
            for det in detections
        ]


if __name__ == "__main__":
    detector = RTDETRR18Detector(sys.argv[1] if len(sys.argv) > 1 else "runs/rtdetr_r18_public_drone/checkpoints/best.pth")
    probe = np.zeros((480, 640, 3), dtype=np.uint8)
    print("warmup predict:", detector.predict(probe))
