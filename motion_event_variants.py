#!/usr/bin/env python3
"""Motion-event variants and short-term watch ROIs for fast, small targets."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from event_roi_yolo_compare import fixed_window


@dataclass(frozen=True)
class MotionComponent:
    x: int
    y: int
    width: int
    height: int
    area: float
    center_x: float
    center_y: float
    compactness: float


@dataclass(frozen=True)
class MotionRoi:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    source: str
    positive_pixels: int
    negative_pixels: int
    track_id: int = -1
    watch_age: int = 0
    negative_x1: int = -1
    negative_y1: int = -1
    negative_x2: int = -1
    negative_y2: int = -1
    negative_center_x: float = -1.0
    negative_center_y: float = -1.0

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def tracking_anchor(self) -> tuple[float, float]:
        """Use the current negative-event centroid as the object location.

        For a dark moving target the negative polarity is the current object
        position, while the positive polarity is mostly its just-vacated
        position.  Falling back to the crop center keeps older callers valid.
        """
        if self.negative_center_x >= 0.0 and self.negative_center_y >= 0.0:
            return self.negative_center_x, self.negative_center_y
        return self.center

    @property
    def has_negative_bounds(self) -> bool:
        return (
            self.negative_x1 >= 0
            and self.negative_y1 >= 0
            and self.negative_x2 > self.negative_x1
            and self.negative_y2 > self.negative_y1
        )


def prepare_gray(frame: np.ndarray, blur_size: int = 3) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if blur_size > 1:
        if blur_size % 2 == 0:
            blur_size += 1
        gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)
    return gray


def signed_masks(diff: np.ndarray, threshold: int, dilate: bool = True) -> tuple[np.ndarray, np.ndarray]:
    positive = np.where(diff >= threshold, 255, 0).astype(np.uint8)
    negative = np.where(diff <= -threshold, 255, 0).astype(np.uint8)
    if dilate:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        positive = cv2.dilate(positive, kernel, iterations=1)
        negative = cv2.dilate(negative, kernel, iterations=1)
    return positive, negative


class TwoFrameSignedDiffer:
    def __init__(self, threshold: int = 12, blur_size: int = 3):
        self.threshold = threshold
        self.blur_size = blur_size
        self.previous: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = prepare_gray(frame, self.blur_size)
        if self.previous is None:
            self.previous = gray
            empty = np.zeros_like(gray)
            return empty, empty
        diff = gray.astype(np.int16) - self.previous.astype(np.int16)
        self.previous = gray
        return signed_masks(diff, self.threshold)


class ThreeFrameSignedDiffer:
    def __init__(
        self,
        mode: str,
        threshold: int = 12,
        blur_size: int = 3,
        intersection_radius: int = 3,
    ):
        if mode not in {"intersection", "union"}:
            raise ValueError(f"Unsupported three-frame mode: {mode}")
        self.mode = mode
        self.threshold = threshold
        self.blur_size = blur_size
        self.intersection_radius = intersection_radius
        self.previous_2: np.ndarray | None = None
        self.previous_1: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = prepare_gray(frame, self.blur_size)
        if self.previous_1 is None:
            self.previous_1 = gray
            empty = np.zeros_like(gray)
            return empty, empty
        if self.previous_2 is None:
            self.previous_2 = self.previous_1
            self.previous_1 = gray
            empty = np.zeros_like(gray)
            return empty, empty

        current_diff = gray.astype(np.int16) - self.previous_1.astype(np.int16)
        previous_diff = self.previous_1.astype(np.int16) - self.previous_2.astype(np.int16)
        current_positive, current_negative = signed_masks(
            current_diff, self.threshold, dilate=False
        )
        previous_positive, previous_negative = signed_masks(
            previous_diff, self.threshold, dilate=False
        )

        if self.mode == "union":
            positive = cv2.bitwise_or(current_positive, previous_positive)
            negative = cv2.bitwise_or(current_negative, previous_negative)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            positive = cv2.dilate(positive, kernel, iterations=1)
            negative = cv2.dilate(negative, kernel, iterations=1)
        else:
            current_motion = cv2.bitwise_or(current_positive, current_negative)
            previous_motion = cv2.bitwise_or(previous_positive, previous_negative)
            overlap = cv2.bitwise_and(current_motion, previous_motion)
            size = self.intersection_radius * 2 + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            support = cv2.dilate(overlap, kernel, iterations=1)
            positive = cv2.bitwise_and(
                cv2.bitwise_or(current_positive, previous_positive), support
            )
            negative = cv2.bitwise_and(
                cv2.bitwise_or(current_negative, previous_negative), support
            )

        self.previous_2 = self.previous_1
        self.previous_1 = gray
        return positive, negative


class MotionCompensatedThreeFrameDiffer:
    """Three-frame signed difference that tolerates inter-frame translation.

    A literal pixel intersection loses a target once its displacement is larger
    than the intersection kernel.  This version keeps current signed components
    only when a motion component existed nearby in the preceding difference.
    It therefore remains a three-frame test while allowing a fast target to move.
    """

    def __init__(
        self,
        threshold: int = 12,
        blur_size: int = 3,
        maximum_displacement: float = 320.0,
        minimum_component_area: float = 2.0,
    ):
        self.threshold = threshold
        self.blur_size = blur_size
        self.maximum_displacement = maximum_displacement
        self.minimum_component_area = minimum_component_area
        self.previous_2: np.ndarray | None = None
        self.previous_1: np.ndarray | None = None

    @staticmethod
    def _component_distance(first: MotionComponent, second: MotionComponent) -> float:
        return math.hypot(
            first.center_x - second.center_x,
            first.center_y - second.center_y,
        )

    def _supported_components(
        self,
        current_mask: np.ndarray,
        previous_components: list[MotionComponent],
    ) -> np.ndarray:
        supported = np.zeros_like(current_mask)
        contours, _ = cv2.findContours(
            current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.minimum_component_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            moments = cv2.moments(contour)
            if moments["m00"]:
                center_x = float(moments["m10"] / moments["m00"])
                center_y = float(moments["m01"] / moments["m00"])
            else:
                center_x = x + width / 2.0
                center_y = y + height / 2.0
            current = MotionComponent(
                x=x,
                y=y,
                width=width,
                height=height,
                area=area,
                center_x=center_x,
                center_y=center_y,
                compactness=min(1.0, area / max(1, width * height)),
            )
            matched = False
            for previous in previous_components:
                distance = self._component_distance(current, previous)
                if distance > self.maximum_displacement:
                    continue
                size_ratio = min(current.area, previous.area) / max(
                    current.area, previous.area
                )
                # Tiny rotor fragments change area abruptly, so the area gate is
                # deliberately loose.  It still rejects an isolated large flash.
                if size_ratio < 0.015 and min(current.area, previous.area) > 8.0:
                    continue
                matched = True
                break
            if matched:
                cv2.drawContours(supported, [contour], -1, 255, thickness=cv2.FILLED)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.dilate(supported, kernel, iterations=1)

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = prepare_gray(frame, self.blur_size)
        if self.previous_1 is None:
            self.previous_1 = gray
            empty = np.zeros_like(gray)
            return empty, empty
        if self.previous_2 is None:
            self.previous_2 = self.previous_1
            self.previous_1 = gray
            empty = np.zeros_like(gray)
            return empty, empty

        current_diff = gray.astype(np.int16) - self.previous_1.astype(np.int16)
        previous_diff = self.previous_1.astype(np.int16) - self.previous_2.astype(
            np.int16
        )
        current_positive, current_negative = signed_masks(
            current_diff, self.threshold, dilate=False
        )
        previous_positive, previous_negative = signed_masks(
            previous_diff, self.threshold, dilate=False
        )
        previous_motion = cv2.bitwise_or(previous_positive, previous_negative)
        previous_components = motion_components(
            previous_motion,
            min_area=self.minimum_component_area,
            limit=192,
        )
        positive = self._supported_components(current_positive, previous_components)
        negative = self._supported_components(current_negative, previous_components)

        self.previous_2 = self.previous_1
        self.previous_1 = gray
        return positive, negative


class StaticBackgroundSignedDiffer:
    def __init__(
        self,
        background: np.ndarray,
        threshold: int = 16,
        blur_size: int = 3,
    ):
        self.background_gray = prepare_gray(background, blur_size)
        self.threshold = threshold
        self.blur_size = blur_size

    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gray = prepare_gray(frame, self.blur_size)
        diff = gray.astype(np.int16) - self.background_gray.astype(np.int16)
        exposure_offset = int(np.median(diff[::8, ::8]))
        diff = diff - exposure_offset
        return signed_masks(diff, self.threshold)


def combine_signed_masks(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    return (
        cv2.bitwise_or(first[0], second[0]),
        cv2.bitwise_or(first[1], second[1]),
    )


def motion_components(
    mask: np.ndarray,
    min_area: float = 2.0,
    max_area: float = 50_000.0,
    limit: int = 96,
) -> list[MotionComponent]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        bounds_area = width * height
        if not bounds_area:
            continue
        moments = cv2.moments(contour)
        if moments["m00"]:
            center_x = float(moments["m10"] / moments["m00"])
            center_y = float(moments["m01"] / moments["m00"])
        else:
            center_x = x + width / 2.0
            center_y = y + height / 2.0
        compactness = min(1.0, area / bounds_area)
        components.append(
            MotionComponent(
                x=x,
                y=y,
                width=width,
                height=height,
                area=area,
                center_x=center_x,
                center_y=center_y,
                compactness=compactness,
            )
        )

    def component_priority(item: MotionComponent) -> float:
        # A drone that rapidly approaches the camera can grow from a few
        # hundred to more than ten thousand event pixels in only a handful of
        # frames.  The former exponential decay after 600 pixels ranked that
        # real target below tiny background flicker exactly when it got large.
        size_score = math.sqrt(min(item.area, 16_000.0))
        size_score /= 1.0 + max(0.0, item.area - 16_000.0) / 80_000.0
        return size_score * math.sqrt(max(item.compactness, 0.02))

    return sorted(components, key=component_priority, reverse=True)[:limit]


def rectangle_iou(first: MotionRoi, second: MotionRoi) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    first_area = max(0, first.x2 - first.x1) * max(0, first.y2 - first.y1)
    second_area = max(0, second.x2 - second.x1) * max(0, second.y2 - second.y1)
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _target_size_score(area: float) -> float:
    # Saturate only after the close-range target scale instead of penalising
    # every component larger than the synthetic-data small-object prior.
    score = math.sqrt(min(area, 16_000.0))
    return score / (1.0 + max(0.0, area - 16_000.0) / 80_000.0)


def select_motion_rois(
    positive_mask: np.ndarray,
    negative_mask: np.ndarray,
    *,
    crop_width: int = 640,
    crop_height: int = 640,
    max_rois: int = 4,
    max_pair_distance: float = 240.0,
    roi_iou_threshold: float = 0.25,
    previous_centers: list[tuple[float, float]] | None = None,
    allow_single_polarity: bool = False,
    source_name: str = "event",
    min_score: float = 0.0,
) -> list[MotionRoi]:
    frame_height, frame_width = positive_mask.shape
    positive_components = motion_components(positive_mask)
    negative_components = motion_components(negative_mask)
    candidates: dict[tuple[int, int, int, int], MotionRoi] = {}
    previous_centers = previous_centers or []

    pair_indices = set()
    for positive_index, positive in enumerate(positive_components):
        if negative_components:
            negative_index = min(
                range(len(negative_components)),
                key=lambda index: math.hypot(
                    positive.center_x - negative_components[index].center_x,
                    positive.center_y - negative_components[index].center_y,
                ),
            )
            pair_indices.add((positive_index, negative_index))
    for negative_index, negative in enumerate(negative_components):
        if positive_components:
            positive_index = min(
                range(len(positive_components)),
                key=lambda index: math.hypot(
                    positive_components[index].center_x - negative.center_x,
                    positive_components[index].center_y - negative.center_y,
                ),
            )
            pair_indices.add((positive_index, negative_index))

    for positive_index, negative_index in pair_indices:
        positive = positive_components[positive_index]
        negative = negative_components[negative_index]
        distance = math.hypot(
            positive.center_x - negative.center_x,
            positive.center_y - negative.center_y,
        )
        if distance > max_pair_distance:
            continue
        pair_area = positive.area + negative.area
        if pair_area <= 0:
            continue
        center_x = (
            positive.center_x * positive.area + negative.center_x * negative.area
        ) / pair_area
        center_y = (
            positive.center_y * positive.area + negative.center_y * negative.area
        ) / pair_area
        x1, y1, x2, y2 = fixed_window(
            center_x,
            center_y,
            frame_width,
            frame_height,
            crop_width,
            crop_height,
        )
        balance = min(positive.area, negative.area) / max(
            positive.area, negative.area
        )
        compactness = math.sqrt(
            max(positive.compactness, 0.02) * max(negative.compactness, 0.02)
        )
        score = _target_size_score(pair_area)
        score *= math.sqrt(max(balance, 0.01))
        score *= math.sqrt(compactness)
        score *= math.exp(-distance / 120.0)
        if previous_centers:
            nearest = min(
                math.hypot(center_x - old_x, center_y - old_y)
                for old_x, old_y in previous_centers
            )
            score *= 1.0 + 0.75 * math.exp(-nearest / 240.0)
        positive_pixels = int(np.count_nonzero(positive_mask[y1:y2, x1:x2]))
        negative_pixels = int(np.count_nonzero(negative_mask[y1:y2, x1:x2]))
        roi = MotionRoi(
            x1=x1,
            y1=y1,
            x2=x2,
            y2=y2,
            score=score,
            source=source_name,
            positive_pixels=positive_pixels,
            negative_pixels=negative_pixels,
        )
        current = candidates.get((x1, y1, x2, y2))
        if current is None or roi.score > current.score:
            candidates[(x1, y1, x2, y2)] = roi

    if allow_single_polarity:
        for polarity, components in (
            ("positive", positive_components),
            ("negative", negative_components),
        ):
            for component in components[:48]:
                x1, y1, x2, y2 = fixed_window(
                    component.center_x,
                    component.center_y,
                    frame_width,
                    frame_height,
                    crop_width,
                    crop_height,
                )
                score = 0.72 * _target_size_score(component.area)
                score *= math.sqrt(max(component.compactness, 0.02))
                if previous_centers:
                    nearest = min(
                        math.hypot(component.center_x - old_x, component.center_y - old_y)
                        for old_x, old_y in previous_centers
                    )
                    score *= 1.0 + 0.75 * math.exp(-nearest / 240.0)
                positive_pixels = int(
                    np.count_nonzero(positive_mask[y1:y2, x1:x2])
                )
                negative_pixels = int(
                    np.count_nonzero(negative_mask[y1:y2, x1:x2])
                )
                roi = MotionRoi(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=score,
                    source=f"{source_name}_{polarity}",
                    positive_pixels=positive_pixels,
                    negative_pixels=negative_pixels,
                )
                current = candidates.get((x1, y1, x2, y2))
                if current is None or roi.score > current.score:
                    candidates[(x1, y1, x2, y2)] = roi

    selected = []
    for candidate in sorted(candidates.values(), key=lambda item: item.score, reverse=True):
        if candidate.score < min_score:
            continue
        if any(rectangle_iou(candidate, existing) > roi_iou_threshold for existing in selected):
            continue
        selected.append(candidate)
        if len(selected) >= max_rois:
            break
    return selected


def _component_bounds(component: MotionComponent) -> tuple[int, int, int, int]:
    return (
        component.x,
        component.y,
        component.x + component.width,
        component.y + component.height,
    )


def _negative_metadata(
    components: list[MotionComponent],
) -> tuple[int, int, int, int, float, float]:
    """Return a hard envelope and area-weighted anchor for negative events."""
    if not components:
        return -1, -1, -1, -1, -1.0, -1.0
    bounds = [_component_bounds(component) for component in components]
    total_area = sum(max(component.area, 1.0) for component in components)
    center_x = sum(
        component.center_x * max(component.area, 1.0) for component in components
    ) / total_area
    center_y = sum(
        component.center_y * max(component.area, 1.0) for component in components
    ) / total_area
    return (
        min(item[0] for item in bounds),
        min(item[1] for item in bounds),
        max(item[2] for item in bounds),
        max(item[3] for item in bounds),
        center_x,
        center_y,
    )


def _point_to_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> tuple[float, float]:
    """Return perpendicular distance and unclamped projection on a segment."""
    px, py = point
    sx, sy = start
    ex, ey = end
    dx = ex - sx
    dy = ey - sy
    length_squared = dx * dx + dy * dy
    if length_squared <= 1e-6:
        return math.hypot(px - sx, py - sy), 0.0
    projection = ((px - sx) * dx + (py - sy) * dy) / length_squared
    closest_x = sx + min(1.0, max(0.0, projection)) * dx
    closest_y = sy + min(1.0, max(0.0, projection)) * dy
    return math.hypot(px - closest_x, py - closest_y), projection


def select_grouped_motion_rois(
    positive_mask: np.ndarray,
    negative_mask: np.ndarray,
    *,
    minimum_crop_size: int = 384,
    maximum_crop_size: int = 896,
    context_margin: int = 48,
    max_rois: int = 4,
    maximum_pair_distance: float = 360.0,
    fragment_distance: float = 96.0,
    roi_iou_threshold: float = 0.18,
    previous_centers: list[tuple[float, float]] | None = None,
    min_score: float = 0.5,
    source_name: str = "three_frame_paired",
) -> list[MotionRoi]:
    """Group opposite-polarity fragments from one moving target into one ROI.

    Each group starts from a strong positive/negative pair.  Additional rotor,
    body, and motion-trail fragments are absorbed when they lie close to the
    pair's motion segment.  The final square is sized from the union of all
    fragments instead of centering separate fixed windows on each component.
    """
    frame_height, frame_width = positive_mask.shape
    positive_components = motion_components(positive_mask, limit=128)
    negative_components = motion_components(negative_mask, limit=128)
    previous_centers = previous_centers or []
    if not positive_components or not negative_components:
        return []

    maximum_event_span = max(32, maximum_crop_size - 2 * context_margin)
    pair_candidates = []
    for positive_index, positive in enumerate(positive_components):
        p_bounds = _component_bounds(positive)
        for negative_index, negative in enumerate(negative_components):
            distance = math.hypot(
                positive.center_x - negative.center_x,
                positive.center_y - negative.center_y,
            )
            if distance > maximum_pair_distance:
                continue
            n_bounds = _component_bounds(negative)
            span_width = max(p_bounds[2], n_bounds[2]) - min(p_bounds[0], n_bounds[0])
            span_height = max(p_bounds[3], n_bounds[3]) - min(p_bounds[1], n_bounds[1])
            if span_width > maximum_event_span or span_height > maximum_event_span:
                continue
            pair_area = positive.area + negative.area
            balance = min(positive.area, negative.area) / max(
                positive.area, negative.area
            )
            compactness = math.sqrt(
                max(positive.compactness, 0.02)
                * max(negative.compactness, 0.02)
            )
            center_x = (positive.center_x + negative.center_x) / 2.0
            center_y = (positive.center_y + negative.center_y) / 2.0
            score = _target_size_score(pair_area)
            score *= 0.35 + 0.65 * math.sqrt(max(balance, 0.01))
            score *= math.sqrt(compactness)
            score *= math.exp(-distance / 300.0)
            if previous_centers:
                nearest = min(
                    math.hypot(center_x - old_x, center_y - old_y)
                    for old_x, old_y in previous_centers
                )
                score *= 1.0 + 1.0 * math.exp(-nearest / 220.0)
            pair_candidates.append(
                (score, positive_index, negative_index, distance)
            )

    used_positive: set[int] = set()
    used_negative: set[int] = set()
    candidates: list[MotionRoi] = []
    all_components = [
        ("positive", index, component)
        for index, component in enumerate(positive_components)
    ] + [
        ("negative", index, component)
        for index, component in enumerate(negative_components)
    ]

    for seed_score, positive_index, negative_index, pair_distance in sorted(
        pair_candidates, reverse=True
    ):
        if positive_index in used_positive or negative_index in used_negative:
            continue
        positive = positive_components[positive_index]
        negative = negative_components[negative_index]
        start = (positive.center_x, positive.center_y)
        end = (negative.center_x, negative.center_y)
        group = [("positive", positive_index, positive), ("negative", negative_index, negative)]
        group_keys = {("positive", positive_index), ("negative", negative_index)}

        # The transverse tolerance grows mildly with displacement because a
        # large/fast drone produces separated rotor fragments and a wider trail.
        transverse_limit = min(
            fragment_distance * 1.65,
            fragment_distance + 0.20 * pair_distance,
        )
        for polarity, index, component in all_components:
            key = (polarity, index)
            if key in group_keys:
                continue
            if polarity == "positive" and index in used_positive:
                continue
            if polarity == "negative" and index in used_negative:
                continue
            distance_to_axis, projection = _point_to_segment_distance(
                (component.center_x, component.center_y), start, end
            )
            endpoint_distance = min(
                math.hypot(component.center_x - start[0], component.center_y - start[1]),
                math.hypot(component.center_x - end[0], component.center_y - end[1]),
            )
            follows_motion_axis = (
                -0.35 <= projection <= 1.35 and distance_to_axis <= transverse_limit
            )
            near_endpoint = endpoint_distance <= fragment_distance
            if not (follows_motion_axis or near_endpoint):
                continue
            tentative = group + [(polarity, index, component)]
            bounds = [_component_bounds(item[2]) for item in tentative]
            span_width = max(item[2] for item in bounds) - min(item[0] for item in bounds)
            span_height = max(item[3] for item in bounds) - min(item[1] for item in bounds)
            if span_width > maximum_event_span or span_height > maximum_event_span:
                continue
            group.append((polarity, index, component))
            group_keys.add(key)

        for polarity, index, _ in group:
            if polarity == "positive":
                used_positive.add(index)
            else:
                used_negative.add(index)

        bounds = [_component_bounds(item[2]) for item in group]
        group_negative_components = [
            item[2] for item in group if item[0] == "negative"
        ]
        (
            negative_x1,
            negative_y1,
            negative_x2,
            negative_y2,
            negative_center_x,
            negative_center_y,
        ) = _negative_metadata(group_negative_components)
        event_x1 = min(item[0] for item in bounds)
        event_y1 = min(item[1] for item in bounds)
        event_x2 = max(item[2] for item in bounds)
        event_y2 = max(item[3] for item in bounds)
        event_width = event_x2 - event_x1
        event_height = event_y2 - event_y1
        side = max(
            minimum_crop_size,
            event_width + 2 * context_margin,
            event_height + 2 * context_margin,
        )
        side = min(maximum_crop_size, int(math.ceil(side / 32.0) * 32))
        center_x = (event_x1 + event_x2) / 2.0
        center_y = (event_y1 + event_y2) / 2.0
        x1, y1, x2, y2 = fixed_window(
            center_x,
            center_y,
            frame_width,
            frame_height,
            side,
            side,
        )
        positive_pixels = int(np.count_nonzero(positive_mask[y1:y2, x1:x2]))
        negative_pixels = int(np.count_nonzero(negative_mask[y1:y2, x1:x2]))
        polarity_balance = min(positive_pixels, negative_pixels) / max(
            1, max(positive_pixels, negative_pixels)
        )
        group_area = sum(item[2].area for item in group)
        score = seed_score
        score *= 1.0 + 0.10 * min(5, len(group) - 2)
        score *= 0.5 + 0.5 * math.sqrt(max(polarity_balance, 0.01))
        score *= 1.0 + 0.08 * math.log1p(group_area)
        if score < min_score:
            continue
        candidates.append(
            MotionRoi(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                score=score,
                source=source_name,
                positive_pixels=positive_pixels,
                negative_pixels=negative_pixels,
                negative_x1=negative_x1,
                negative_y1=negative_y1,
                negative_x2=negative_x2,
                negative_y2=negative_y2,
                negative_center_x=negative_center_x,
                negative_center_y=negative_center_y,
            )
        )

    # Two seeds from the same physical object can survive when rotor fragments
    # form separate pair axes.  Merge overlapping candidate windows and rebuild
    # one envelope so their full positive/negative support is not silently lost
    # by ordinary NMS.
    merged_candidates = sorted(candidates, key=lambda item: item.score, reverse=True)
    changed = True
    while changed:
        changed = False
        for first_index in range(len(merged_candidates)):
            if changed:
                break
            first = merged_candidates[first_index]
            for second_index in range(first_index + 1, len(merged_candidates)):
                second = merged_candidates[second_index]
                horizontal_gap = max(
                    0,
                    max(first.x1, second.x1) - min(first.x2, second.x2),
                )
                vertical_gap = max(
                    0,
                    max(first.y1, second.y1) - min(first.y2, second.y2),
                )
                touching = (
                    horizontal_gap <= context_margin
                    and vertical_gap <= context_margin
                )
                if rectangle_iou(first, second) < 0.05 and not touching:
                    continue
                union_x1 = min(first.x1, second.x1)
                union_y1 = min(first.y1, second.y1)
                union_x2 = max(first.x2, second.x2)
                union_y2 = max(first.y2, second.y2)
                negative_items = [
                    item for item in (first, second) if item.has_negative_bounds
                ]
                if negative_items:
                    negative_x1 = min(item.negative_x1 for item in negative_items)
                    negative_y1 = min(item.negative_y1 for item in negative_items)
                    negative_x2 = max(item.negative_x2 for item in negative_items)
                    negative_y2 = max(item.negative_y2 for item in negative_items)
                    negative_weight = sum(
                        max(1, item.negative_pixels) for item in negative_items
                    )
                    negative_center_x = sum(
                        item.negative_center_x * max(1, item.negative_pixels)
                        for item in negative_items
                    ) / negative_weight
                    negative_center_y = sum(
                        item.negative_center_y * max(1, item.negative_pixels)
                        for item in negative_items
                    ) / negative_weight
                else:
                    negative_x1 = negative_y1 = negative_x2 = negative_y2 = -1
                    negative_center_x = negative_center_y = -1.0
                side = int(
                    math.ceil(
                        (
                            max(union_x2 - union_x1, union_y2 - union_y1)
                            + context_margin
                        )
                        / 32.0
                    )
                    * 32
                )
                side = max(minimum_crop_size, side)
                if side > maximum_crop_size:
                    continue
                center_x = (
                    negative_center_x
                    if negative_center_x >= 0.0
                    else (union_x1 + union_x2) / 2.0
                )
                center_y = (
                    negative_center_y
                    if negative_center_y >= 0.0
                    else (union_y1 + union_y2) / 2.0
                )
                if negative_x1 >= 0:
                    center_x = min(
                        max(center_x, negative_x2 - side / 2.0),
                        negative_x1 + side / 2.0,
                    )
                    center_y = min(
                        max(center_y, negative_y2 - side / 2.0),
                        negative_y1 + side / 2.0,
                    )
                x1, y1, x2, y2 = fixed_window(
                    center_x,
                    center_y,
                    frame_width,
                    frame_height,
                    side,
                    side,
                )
                merged = MotionRoi(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=max(first.score, second.score)
                    + 0.20 * min(first.score, second.score),
                    source=source_name,
                    positive_pixels=int(
                        np.count_nonzero(positive_mask[y1:y2, x1:x2])
                    ),
                    negative_pixels=int(
                        np.count_nonzero(negative_mask[y1:y2, x1:x2])
                    ),
                    negative_x1=negative_x1,
                    negative_y1=negative_y1,
                    negative_x2=negative_x2,
                    negative_y2=negative_y2,
                    negative_center_x=negative_center_x,
                    negative_center_y=negative_center_y,
                )
                merged_candidates = [
                    item
                    for index, item in enumerate(merged_candidates)
                    if index not in {first_index, second_index}
                ]
                merged_candidates.append(merged)
                merged_candidates.sort(key=lambda item: item.score, reverse=True)
                changed = True
                break

    selected: list[MotionRoi] = []
    for candidate in merged_candidates:
        if any(
            rectangle_iou(candidate, existing) > roi_iou_threshold
            for existing in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= max_rois:
            break
    return selected


@dataclass
class _WatchTrack:
    track_id: int
    center_x: float
    center_y: float
    velocity_x: float
    velocity_y: float
    acceleration_x: float
    acceleration_y: float
    ttl: int
    hits: int
    score: float
    positive_pixels: int
    negative_pixels: int
    box_side: int


class MotionWatchTracker:
    """Track the current negative-event endpoint and bridge short event gaps."""

    def __init__(
        self,
        crop_width: int = 640,
        crop_height: int = 640,
        max_rois: int = 4,
        max_ttl: int = 6,
        min_hits: int = 2,
        min_watch_speed: float = 0.0,
        match_distance: float = 360.0,
        roi_iou_threshold: float = 0.25,
        maximum_crop_size: int = 896,
        context_margin: int = 48,
    ):
        self.crop_width = crop_width
        self.crop_height = crop_height
        self.max_rois = max_rois
        self.max_ttl = max_ttl
        self.min_hits = min_hits
        self.min_watch_speed = min_watch_speed
        self.match_distance = match_distance
        self.roi_iou_threshold = roi_iou_threshold
        self.maximum_crop_size = maximum_crop_size
        self.context_margin = context_margin
        self.tracks: list[_WatchTrack] = []
        self.next_track_id = 1

    @staticmethod
    def _predicted_anchor(track: _WatchTrack) -> tuple[float, float]:
        return (
            track.center_x + track.velocity_x + 0.5 * track.acceleration_x,
            track.center_y + track.velocity_y + 0.5 * track.acceleration_y,
        )

    def _apply_measurement(
        self,
        track: _WatchTrack,
        center_x: float,
        center_y: float,
    ) -> None:
        measured_velocity_x = center_x - track.center_x
        measured_velocity_y = center_y - track.center_y
        old_velocity_x = track.velocity_x
        old_velocity_y = track.velocity_y
        # Give the newest displacement most of the weight.  This matters when
        # an approaching drone accelerates by hundreds of pixels per frame.
        if track.hits <= 1:
            track.velocity_x = measured_velocity_x
            track.velocity_y = measured_velocity_y
        else:
            track.velocity_x = 0.25 * old_velocity_x + 0.75 * measured_velocity_x
            track.velocity_y = 0.25 * old_velocity_y + 0.75 * measured_velocity_y
        track.acceleration_x = (
            0.55 * track.acceleration_x
            + 0.45 * (track.velocity_x - old_velocity_x)
        )
        track.acceleration_y = (
            0.55 * track.acceleration_y
            + 0.45 * (track.velocity_y - old_velocity_y)
        )
        speed = math.hypot(track.velocity_x, track.velocity_y)
        maximum_speed = max(self.match_distance, 1.0)
        if speed > maximum_speed:
            scale = maximum_speed / speed
            track.velocity_x *= scale
            track.velocity_y *= scale
        track.center_x = center_x
        track.center_y = center_y

    @staticmethod
    def _roi_negative_union(
        items: list[MotionRoi],
    ) -> tuple[int, int, int, int]:
        valid = [item for item in items if item.has_negative_bounds]
        if not valid:
            return -1, -1, -1, -1
        return (
            min(item.negative_x1 for item in valid),
            min(item.negative_y1 for item in valid),
            max(item.negative_x2 for item in valid),
            max(item.negative_y2 for item in valid),
        )

    def _merge_transition_outputs(
        self,
        outputs: list[MotionRoi],
        matched_track_ids: set[int],
        frame_width: int,
        frame_height: int,
    ) -> list[MotionRoi]:
        """Merge split-to-large transition boxes instead of deleting one.

        Previously the final IoU suppression kept the higher-scored lower box
        and silently discarded the target box for one frame.  A merge is only
        made when the combined square remains within the configured crop cap.
        The older/more established track ID survives the hand-off.
        """
        merged = list(outputs)
        changed = True
        while changed:
            changed = False
            for first_index, first in enumerate(merged):
                if changed or first.source == "watch":
                    continue
                for second_index in range(first_index + 1, len(merged)):
                    second = merged[second_index]
                    if second.source == "watch":
                        continue
                    union_x1 = min(first.x1, second.x1)
                    union_y1 = min(first.y1, second.y1)
                    union_x2 = max(first.x2, second.x2)
                    union_y2 = max(first.y2, second.y2)
                    horizontal_gap = max(
                        0,
                        max(first.x1, second.x1) - min(first.x2, second.x2),
                    )
                    vertical_gap = max(
                        0,
                        max(first.y1, second.y1) - min(first.y2, second.y2),
                    )
                    touching = (
                        horizontal_gap <= self.context_margin
                        and vertical_gap <= self.context_margin
                    )
                    if rectangle_iou(first, second) < 0.05 and not touching:
                        continue
                    side = int(
                        math.ceil(
                            (
                                max(union_x2 - union_x1, union_y2 - union_y1)
                                + self.context_margin
                            )
                            / 32.0
                        )
                        * 32
                    )
                    side = max(max(self.crop_width, self.crop_height), side)
                    if side > self.maximum_crop_size:
                        continue
                    first_track = next(
                        (item for item in self.tracks if item.track_id == first.track_id),
                        None,
                    )
                    second_track = next(
                        (item for item in self.tracks if item.track_id == second.track_id),
                        None,
                    )
                    survivor_track = max(
                        (item for item in (first_track, second_track) if item is not None),
                        key=lambda item: (
                            item.hits,
                            math.hypot(item.velocity_x, item.velocity_y),
                            item.score,
                        ),
                        default=first_track or second_track,
                    )
                    survivor_id = (
                        survivor_track.track_id
                        if survivor_track is not None
                        else first.track_id
                    )
                    anchor_roi = max(
                        (first, second),
                        key=lambda item: (
                            item.negative_pixels,
                            item.score,
                        ),
                    )
                    negative_x1, negative_y1, negative_x2, negative_y2 = (
                        self._roi_negative_union([first, second])
                    )
                    center_x, center_y = anchor_roi.tracking_anchor
                    if negative_x1 >= 0:
                        # Bias the merged crop toward the current negative
                        # endpoint, then shift only as much as needed to keep
                        # every associated negative event inside.
                        center_x = min(
                            max(center_x, negative_x2 - side / 2.0),
                            negative_x1 + side / 2.0,
                        )
                        center_y = min(
                            max(center_y, negative_y2 - side / 2.0),
                            negative_y1 + side / 2.0,
                        )
                    x1, y1, x2, y2 = fixed_window(
                        center_x,
                        center_y,
                        frame_width,
                        frame_height,
                        side,
                        side,
                    )
                    combined = MotionRoi(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        score=max(first.score, second.score)
                        + 0.20 * min(first.score, second.score),
                        source="three_frame_merged",
                        positive_pixels=first.positive_pixels + second.positive_pixels,
                        negative_pixels=first.negative_pixels + second.negative_pixels,
                        track_id=survivor_id,
                        negative_x1=negative_x1,
                        negative_y1=negative_y1,
                        negative_x2=negative_x2,
                        negative_y2=negative_y2,
                        negative_center_x=anchor_roi.tracking_anchor[0],
                        negative_center_y=anchor_roi.tracking_anchor[1],
                    )
                    absorbed_ids = {
                        item.track_id
                        for item in (first, second)
                        if item.track_id >= 0 and item.track_id != survivor_id
                    }
                    if survivor_track is not None:
                        if anchor_roi.track_id != survivor_id:
                            self._apply_measurement(
                                survivor_track,
                                anchor_roi.tracking_anchor[0],
                                anchor_roi.tracking_anchor[1],
                            )
                        survivor_track.box_side = max(survivor_track.box_side, side)
                        survivor_track.score = combined.score
                    self.tracks = [
                        item for item in self.tracks if item.track_id not in absorbed_ids
                    ]
                    matched_track_ids.difference_update(absorbed_ids)
                    matched_track_ids.add(survivor_id)
                    merged = [
                        item
                        for index, item in enumerate(merged)
                        if index not in {first_index, second_index}
                    ]
                    merged.append(combined)
                    changed = True
                    break
        return merged

    def _negative_snap(
        self,
        track: _WatchTrack,
        predicted_x: float,
        predicted_y: float,
        negative_components: list[MotionComponent],
        claimed_components: set[int],
    ) -> tuple[list[int], tuple[int, int, int, int, float, float]] | None:
        speed = math.hypot(track.velocity_x, track.velocity_y)
        search_radius = min(
            self.match_distance,
            max(96.0, 2.0 * speed + 96.0),
        )
        available = [
            (index, component)
            for index, component in enumerate(negative_components)
            if index not in claimed_components
        ]
        if not available:
            return None
        seed_index, seed = min(
            available,
            key=lambda item: math.hypot(
                item[1].center_x - predicted_x,
                item[1].center_y - predicted_y,
            )
            - 1.5 * math.sqrt(max(item[1].area, 1.0)),
        )
        seed_distance = math.hypot(
            seed.center_x - predicted_x,
            seed.center_y - predicted_y,
        )
        if seed_distance > search_radius:
            return None

        group_radius = max(128.0, 0.65 * track.box_side)
        grouped = [(seed_index, seed)]
        for index, component in available:
            if index == seed_index:
                continue
            if math.hypot(
                component.center_x - seed.center_x,
                component.center_y - seed.center_y,
            ) > group_radius:
                continue
            tentative = [item[1] for item in grouped] + [component]
            bounds = [_component_bounds(item) for item in tentative]
            if (
                max(item[2] for item in bounds) - min(item[0] for item in bounds)
                > self.maximum_crop_size - 2 * self.context_margin
                or max(item[3] for item in bounds) - min(item[1] for item in bounds)
                > self.maximum_crop_size - 2 * self.context_margin
            ):
                continue
            grouped.append((index, component))
        metadata = _negative_metadata([item[1] for item in grouped])
        return [item[0] for item in grouped], metadata

    def update(
        self,
        proposals: list[MotionRoi],
        frame_width: int,
        frame_height: int,
        negative_mask: np.ndarray | None = None,
    ) -> list[MotionRoi]:
        matched_track_ids = set()
        outputs: list[MotionRoi] = []
        for proposal in sorted(proposals, key=lambda item: item.score, reverse=True):
            center_x, center_y = proposal.tracking_anchor
            available = [
                track for track in self.tracks if track.track_id not in matched_track_ids
            ]
            track = min(
                available,
                key=lambda item: math.hypot(
                    center_x - self._predicted_anchor(item)[0],
                    center_y - self._predicted_anchor(item)[1],
                ),
                default=None,
            )
            distance = (
                math.hypot(
                    center_x - self._predicted_anchor(track)[0],
                    center_y - self._predicted_anchor(track)[1],
                )
                if track is not None
                else math.inf
            )
            if track is None or distance > self.match_distance:
                track = _WatchTrack(
                    track_id=self.next_track_id,
                    center_x=center_x,
                    center_y=center_y,
                    velocity_x=0.0,
                    velocity_y=0.0,
                    acceleration_x=0.0,
                    acceleration_y=0.0,
                    ttl=self.max_ttl,
                    hits=1,
                    score=proposal.score,
                    positive_pixels=proposal.positive_pixels,
                    negative_pixels=proposal.negative_pixels,
                    box_side=max(
                        self.crop_width,
                        self.crop_height,
                        proposal.x2 - proposal.x1,
                        proposal.y2 - proposal.y1,
                    ),
                )
                self.next_track_id += 1
                self.tracks.append(track)
            else:
                self._apply_measurement(track, center_x, center_y)
                track.ttl = self.max_ttl
                track.hits += 1
                track.score = proposal.score
                track.positive_pixels = proposal.positive_pixels
                track.negative_pixels = proposal.negative_pixels
                track.box_side = min(
                    self.maximum_crop_size,
                    max(
                        self.crop_width,
                        self.crop_height,
                        proposal.x2 - proposal.x1,
                        proposal.y2 - proposal.y1,
                    ),
                )
            matched_track_ids.add(track.track_id)
            outputs.append(replace(proposal, track_id=track.track_id))

        outputs = self._merge_transition_outputs(
            outputs,
            matched_track_ids,
            frame_width,
            frame_height,
        )

        negative_components = (
            motion_components(negative_mask, min_area=2.0, limit=192)
            if negative_mask is not None
            else []
        )
        claimed_components: set[int] = set()
        for index, component in enumerate(negative_components):
            if any(
                roi.has_negative_bounds
                and roi.negative_x1 <= component.center_x <= roi.negative_x2
                and roi.negative_y1 <= component.center_y <= roi.negative_y2
                for roi in outputs
            ):
                claimed_components.add(index)

        surviving_tracks = []
        for track in self.tracks:
            if track.track_id in matched_track_ids:
                surviving_tracks.append(track)
                continue
            track.ttl -= 1
            if track.ttl <= 0:
                continue
            predicted_x, predicted_y = self._predicted_anchor(track)
            predicted_x = min(max(predicted_x, 0.0), float(frame_width))
            predicted_y = min(max(predicted_y, 0.0), float(frame_height))
            negative_metadata = (-1, -1, -1, -1, -1.0, -1.0)
            snap = self._negative_snap(
                track,
                predicted_x,
                predicted_y,
                negative_components,
                claimed_components,
            )
            if snap is not None and track.hits >= self.min_hits:
                component_indices, negative_metadata = snap
                claimed_components.update(component_indices)
                _, _, _, _, measured_x, measured_y = negative_metadata
                self._apply_measurement(track, measured_x, measured_y)
            else:
                track.center_x = predicted_x
                track.center_y = predicted_y
                track.velocity_x += track.acceleration_x
                track.velocity_y += track.acceleration_y
            surviving_tracks.append(track)
            if track.hits < self.min_hits or math.hypot(
                track.velocity_x, track.velocity_y
            ) < self.min_watch_speed:
                continue
            (
                negative_x1,
                negative_y1,
                negative_x2,
                negative_y2,
                negative_center_x,
                negative_center_y,
            ) = negative_metadata
            required_side = track.box_side
            if negative_x1 >= 0:
                required_side = max(
                    required_side,
                    negative_x2 - negative_x1 + 2 * self.context_margin,
                    negative_y2 - negative_y1 + 2 * self.context_margin,
                )
            side = min(
                self.maximum_crop_size,
                max(
                    self.crop_width,
                    self.crop_height,
                    int(math.ceil(required_side / 32.0) * 32),
                ),
            )
            box_center_x = (
                (negative_x1 + negative_x2) / 2.0
                if negative_x1 >= 0
                else track.center_x
            )
            box_center_y = (
                (negative_y1 + negative_y2) / 2.0
                if negative_y1 >= 0
                else track.center_y
            )
            x1, y1, x2, y2 = fixed_window(
                box_center_x,
                box_center_y,
                frame_width,
                frame_height,
                side,
                side,
            )
            watch_age = self.max_ttl - track.ttl + 1
            outputs.append(
                MotionRoi(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=track.score * (track.ttl / self.max_ttl),
                    source="watch",
                    positive_pixels=track.positive_pixels,
                    negative_pixels=track.negative_pixels,
                    track_id=track.track_id,
                    watch_age=watch_age,
                    negative_x1=negative_x1,
                    negative_y1=negative_y1,
                    negative_x2=negative_x2,
                    negative_y2=negative_y2,
                    negative_center_x=negative_center_x,
                    negative_center_y=negative_center_y,
                )
            )
        self.tracks = surviving_tracks

        selected = []
        for candidate in sorted(
            outputs,
            key=lambda item: (
                item.source != "watch",
                item.score,
                -item.watch_age,
            ),
            reverse=True,
        ):
            # Never let an unrelated current-event box erase another current
            # track.  Suppression is reserved for a WATCH duplicated by its
            # own newly reacquired event box, or heavily overlapping WATCHes.
            if any(
                (
                    candidate.track_id == existing.track_id
                    and rectangle_iou(candidate, existing) > self.roi_iou_threshold
                )
                or (
                    candidate.source == "watch"
                    and existing.source != "watch"
                    and rectangle_iou(candidate, existing) > 0.05
                )
                or (
                    candidate.source == "watch"
                    and existing.source == "watch"
                    and rectangle_iou(candidate, existing) > 0.35
                )
                for existing in selected
            ):
                continue
            selected.append(candidate)
            if len(selected) >= self.max_rois:
                break
        return selected
