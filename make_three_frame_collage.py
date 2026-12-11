import csv
import os

import cv2
import numpy as np

from main import ThreeFrameDiffer


VIDEO_PATH = "input/recording_20260513_dianwangshipai.avi"
ANNOTATION_PATH = "annotations/original_video_ground_truth/annotations.csv"
OUTPUT_DIR = "output/three_frame_diff"

COLLAGE_PATH = os.path.join(OUTPUT_DIR, "three_frame_same_frame_collage.png")
MASK_CROP_PATH = os.path.join(OUTPUT_DIR, "collage_01_three_frame_diff_mask.png")
EVENT_BLACK_CROP_PATH = os.path.join(OUTPUT_DIR, "collage_02_events_black.png")
EVENT_RGB_CROP_PATH = os.path.join(OUTPUT_DIR, "collage_03_events_rgb.png")
TOP_N = 5
MIN_FRAME_GAP = 12


def read_annotations(path):
    annotations = {}

    with open(path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            frame_index = int(row["frame_index"])
            box = (
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"]),
            )
            annotations.setdefault(frame_index, []).append(box)

    return annotations


def make_event_black_visual(positive_mask, negative_mask):
    visual = np.zeros((positive_mask.shape[0], positive_mask.shape[1], 3), dtype=np.uint8)
    paint_events(visual, positive_mask, negative_mask)
    return visual


def make_event_rgb_visual(frame, positive_mask, negative_mask, alpha=0.85):
    event_layer = np.zeros_like(frame)
    paint_events(event_layer, positive_mask, negative_mask)
    return cv2.addWeighted(frame, 1.0, event_layer, alpha, 0)


def paint_events(image, positive_mask, negative_mask):
    image[positive_mask > 0] = (0, 0, 255)
    image[negative_mask > 0] = (255, 0, 0)
    overlap = cv2.bitwise_and(positive_mask, negative_mask)
    image[overlap > 0] = (255, 0, 255)


def score_boxes(positive_mask, negative_mask, boxes):
    event_mask = cv2.bitwise_or(positive_mask, negative_mask)
    score = 0

    for box in boxes:
        x1, y1, x2, y2 = map(int, map(round, box))
        x1 = max(0, min(event_mask.shape[1], x1))
        x2 = max(0, min(event_mask.shape[1], x2))
        y1 = max(0, min(event_mask.shape[0], y1))
        y2 = max(0, min(event_mask.shape[0], y2))

        if x2 <= x1 or y2 <= y1:
            continue

        score += int(np.count_nonzero(event_mask[y1:y2, x1:x2]))

    return score


def collect_candidate_frames(video_path, annotations):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"视频打开失败: {video_path}")

    differ = ThreeFrameDiffer(threshold=20, blur_size=5, min_area=20)
    frame_id = 0
    candidates = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = differ.detect(frame)
        if result is None:
            frame_id += 1
            continue

        center_frame, three_frame_mask, positive_mask, negative_mask = result
        center_frame_id = frame_id - 1
        boxes = annotations.get(center_frame_id, [])

        if boxes:
            score = score_boxes(positive_mask, negative_mask, boxes)
            if score > 0:
                candidates.append(
                    {
                        "frame_id": center_frame_id,
                        "frame": center_frame.copy(),
                        "mask": three_frame_mask.copy(),
                        "positive": positive_mask.copy(),
                        "negative": negative_mask.copy(),
                        "boxes": boxes,
                        "score": score,
                    }
                )

        frame_id += 1

    cap.release()

    if not candidates:
        raise RuntimeError("没有在标注帧中找到有事件响应的无人机。")

    return candidates


def select_spaced_top_frames(candidates, top_n=TOP_N, min_frame_gap=MIN_FRAME_GAP):
    selected = []

    for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if len(selected) >= top_n:
            break

        if any(
            abs(candidate["frame_id"] - item["frame_id"]) < min_frame_gap
            for item in selected
        ):
            continue

        selected.append(candidate)

    if len(selected) >= top_n:
        return selected

    for candidate in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if len(selected) >= top_n:
            break

        if any(candidate["frame_id"] == item["frame_id"] for item in selected):
            continue

        selected.append(candidate)

    return selected


def crop_box_from_annotations(boxes, frame_w, frame_h, crop_size=760):
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)

    cx = int(round((x1 + x2) / 2))
    cy = int(round((y1 + y2) / 2))
    half = crop_size // 2

    crop_x1 = max(0, cx - half)
    crop_y1 = max(0, cy - half)
    crop_x2 = min(frame_w, crop_x1 + crop_size)
    crop_y2 = min(frame_h, crop_y1 + crop_size)
    crop_x1 = max(0, crop_x2 - crop_size)
    crop_y1 = max(0, crop_y2 - crop_size)

    return crop_x1, crop_y1, crop_x2, crop_y2


def crop_image(image, crop_box):
    x1, y1, x2, y2 = crop_box
    return image[y1:y2, x1:x2]


def make_collage(images, gutter=22):
    height = max(image.shape[0] for image in images)
    width = max(image.shape[1] for image in images)
    resized = [cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA) for image in images]

    collage_h = height
    collage_w = width * len(resized) + gutter * (len(resized) - 1)
    collage = np.full((collage_h, collage_w, 3), 255, dtype=np.uint8)

    x = 0
    for image in resized:
        collage[:, x:x + width] = image
        x += width + gutter

    return collage


def render_candidate(candidate):
    frame_h, frame_w = candidate["frame"].shape[:2]
    crop_box = crop_box_from_annotations(candidate["boxes"], frame_w, frame_h)

    mask_visual = cv2.cvtColor(candidate["mask"], cv2.COLOR_GRAY2BGR)
    event_black = make_event_black_visual(candidate["positive"], candidate["negative"])
    event_rgb = make_event_rgb_visual(candidate["frame"], candidate["positive"], candidate["negative"])

    mask_crop = crop_image(mask_visual, crop_box)
    event_black_crop = crop_image(event_black, crop_box)
    event_rgb_crop = crop_image(event_rgb, crop_box)
    collage = make_collage([mask_crop, event_black_crop, event_rgb_crop])

    return mask_crop, event_black_crop, event_rgb_crop, collage


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    annotations = read_annotations(ANNOTATION_PATH)
    candidates = collect_candidate_frames(VIDEO_PATH, annotations)
    selected = select_spaced_top_frames(candidates)

    first_mask_crop = None
    first_event_black_crop = None
    first_event_rgb_crop = None
    first_collage = None

    print("selected frames:")
    for index, candidate in enumerate(selected, start=1):
        mask_crop, event_black_crop, event_rgb_crop, collage = render_candidate(candidate)
        frame_id = candidate["frame_id"]
        prefix = f"choice_{index:02d}_frame_{frame_id:04d}"

        collage_path = os.path.join(OUTPUT_DIR, f"{prefix}_collage.png")
        mask_crop_path = os.path.join(OUTPUT_DIR, f"{prefix}_three_frame_diff_mask.png")
        event_black_path = os.path.join(OUTPUT_DIR, f"{prefix}_events_black.png")
        event_rgb_path = os.path.join(OUTPUT_DIR, f"{prefix}_events_rgb.png")

        cv2.imwrite(collage_path, collage)
        cv2.imwrite(mask_crop_path, mask_crop)
        cv2.imwrite(event_black_path, event_black_crop)
        cv2.imwrite(event_rgb_path, event_rgb_crop)

        if index == 1:
            first_mask_crop = mask_crop
            first_event_black_crop = event_black_crop
            first_event_rgb_crop = event_rgb_crop
            first_collage = collage

        print(f"{index}. frame={frame_id}, score={candidate['score']}, collage={collage_path}")

    if first_collage is not None:
        cv2.imwrite(MASK_CROP_PATH, first_mask_crop)
        cv2.imwrite(EVENT_BLACK_CROP_PATH, first_event_black_crop)
        cv2.imwrite(EVENT_RGB_CROP_PATH, first_event_rgb_crop)
        cv2.imwrite(COLLAGE_PATH, first_collage)


if __name__ == "__main__":
    main()
