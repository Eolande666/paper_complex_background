#!/usr/bin/env python3
"""Detection-level consistency checks for signed frame-difference events."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class EventConsistency:
    """Measurements used to decide whether a YOLO box has local event support."""

    passed: bool
    reason: str
    bbox_x1: int
    bbox_y1: int
    bbox_x2: int
    bbox_y2: int
    support_x1: int
    support_y1: int
    support_x2: int
    support_y2: int
    margin_pixels: int
    bbox_area: int
    support_area: int
    bbox_positive_pixels: int
    bbox_negative_pixels: int
    bbox_event_pixels: int
    bbox_event_density: float
    support_positive_pixels: int
    support_negative_pixels: int
    support_event_pixels: int
    support_polarity_balance: float
    required_polarity_pixels: int
    required_bbox_event_pixels: int

    def to_dict(self) -> dict:
        return asdict(self)


def event_integral(mask: np.ndarray) -> np.ndarray:
    """Build an integral image for constant-time event-pixel queries."""

    binary = np.asarray(mask > 0, dtype=np.uint8)
    return cv2.integral(binary, sdepth=cv2.CV_32S)


def rectangle_sum(
    integral: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> int:
    return int(
        integral[y2, x2]
        - integral[y1, x2]
        - integral[y2, x1]
        + integral[y1, x1]
    )


def assess_event_consistency(
    xyxy: list[float] | tuple[float, float, float, float],
    positive_integral: np.ndarray,
    negative_integral: np.ndarray,
    *,
    expand_ratio: float = 0.25,
    min_margin: int = 12,
    max_margin: int = 48,
    min_polarity_pixels: int = 8,
    min_polarity_density: float = 0.0002,
    min_bbox_event_pixels: int = 8,
    min_bbox_event_density: float = 0.01,
    min_polarity_balance: float = 0.02,
) -> EventConsistency:
    """Require a YOLO box to be locally supported by both event polarities.

    The original box must contain a minimum density of signed events. A small,
    capped expansion accommodates the displacement between the current and
    previous frame, but both positive and negative events must be present in
    that local support region. The cap prevents a large YOLO box from borrowing
    evidence from an unrelated part of a 640x640 crop.
    """

    frame_height = positive_integral.shape[0] - 1
    frame_width = positive_integral.shape[1] - 1
    x1 = max(0, min(frame_width, int(math.floor(float(xyxy[0])))))
    y1 = max(0, min(frame_height, int(math.floor(float(xyxy[1])))))
    x2 = max(0, min(frame_width, int(math.ceil(float(xyxy[2])))))
    y2 = max(0, min(frame_height, int(math.ceil(float(xyxy[3])))))

    width = max(0, x2 - x1)
    height = max(0, y2 - y1)
    bbox_area = width * height
    margin = int(
        round(min(max_margin, max(min_margin, expand_ratio * max(width, height))))
    )
    support_x1 = max(0, x1 - margin)
    support_y1 = max(0, y1 - margin)
    support_x2 = min(frame_width, x2 + margin)
    support_y2 = min(frame_height, y2 + margin)
    support_area = max(0, support_x2 - support_x1) * max(
        0, support_y2 - support_y1
    )

    bbox_positive = rectangle_sum(positive_integral, x1, y1, x2, y2)
    bbox_negative = rectangle_sum(negative_integral, x1, y1, x2, y2)
    support_positive = rectangle_sum(
        positive_integral, support_x1, support_y1, support_x2, support_y2
    )
    support_negative = rectangle_sum(
        negative_integral, support_x1, support_y1, support_x2, support_y2
    )
    bbox_events = bbox_positive + bbox_negative
    support_events = support_positive + support_negative
    bbox_density = bbox_events / bbox_area if bbox_area else 0.0
    polarity_balance = (
        min(support_positive, support_negative) / max(support_positive, support_negative)
        if support_positive and support_negative
        else 0.0
    )
    required_polarity = max(
        min_polarity_pixels,
        int(math.ceil(support_area * min_polarity_density)),
    )
    required_bbox_events = max(
        min_bbox_event_pixels,
        int(math.ceil(bbox_area * min_bbox_event_density)),
    )

    failures = []
    if bbox_area == 0:
        failures.append("invalid_box")
    if support_positive < required_polarity:
        failures.append("insufficient_positive_events")
    if support_negative < required_polarity:
        failures.append("insufficient_negative_events")
    if bbox_events < required_bbox_events:
        failures.append("insufficient_events_inside_box")
    if polarity_balance < min_polarity_balance:
        failures.append("unbalanced_event_polarity")

    return EventConsistency(
        passed=not failures,
        reason="pass" if not failures else ";".join(failures),
        bbox_x1=x1,
        bbox_y1=y1,
        bbox_x2=x2,
        bbox_y2=y2,
        support_x1=support_x1,
        support_y1=support_y1,
        support_x2=support_x2,
        support_y2=support_y2,
        margin_pixels=margin,
        bbox_area=bbox_area,
        support_area=support_area,
        bbox_positive_pixels=bbox_positive,
        bbox_negative_pixels=bbox_negative,
        bbox_event_pixels=bbox_events,
        bbox_event_density=bbox_density,
        support_positive_pixels=support_positive,
        support_negative_pixels=support_negative,
        support_event_pixels=support_events,
        support_polarity_balance=polarity_balance,
        required_polarity_pixels=required_polarity,
        required_bbox_event_pixels=required_bbox_events,
    )
