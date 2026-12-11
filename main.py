import argparse
import os

import cv2
import numpy as np


DEFAULT_VIDEO = "input/recording_20260513_dianwangshipai.avi"
DEFAULT_OUTPUT_DIR = "output/three_frame_diff"


class ThreeFrameDiffer:
    """Three-frame differencing with positive/negative event polarity."""

    def __init__(self, threshold=20, blur_size=5, min_area=20):
        self.threshold = threshold
        self.blur_size = blur_size
        self.min_area = min_area
        self.frames = []
        self.grays = []

    def detect(self, frame):
        gray = self._prepare_gray(frame)
        self.frames.append(frame.copy())
        self.grays.append(gray)

        if len(self.grays) < 3:
            return None

        prev_gray, center_gray, next_gray = self.grays
        center_frame = self.frames[1]
        diff_prev = cv2.absdiff(center_gray, prev_gray)
        diff_next = cv2.absdiff(next_gray, center_gray)
        signed_center = center_gray.astype(np.int16) - prev_gray.astype(np.int16)

        _, mask_prev = cv2.threshold(
            diff_prev,
            self.threshold,
            255,
            cv2.THRESH_BINARY,
        )
        _, mask_next = cv2.threshold(
            diff_next,
            self.threshold,
            255,
            cv2.THRESH_BINARY,
        )

        three_frame_mask = cv2.bitwise_and(mask_prev, mask_next)
        three_frame_mask = self._clean_mask(three_frame_mask)

        positive_mask = np.where(
            (three_frame_mask > 0) & (signed_center >= self.threshold),
            255,
            0,
        ).astype(np.uint8)
        negative_mask = np.where(
            (three_frame_mask > 0) & (signed_center <= -self.threshold),
            255,
            0,
        ).astype(np.uint8)

        positive_mask = self._clean_mask(positive_mask)
        negative_mask = self._clean_mask(negative_mask)

        self.frames.pop(0)
        self.grays.pop(0)

        return center_frame, three_frame_mask, positive_mask, negative_mask

    def first_frame(self):
        if not self.frames:
            return None

        return self.frames[0]

    def flush_last_frame(self):
        if not self.frames:
            return None

        return self.frames[-1]

    def _prepare_gray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.blur_size > 1:
            blur_size = self.blur_size
            if blur_size % 2 == 0:
                blur_size += 1
            gray = cv2.GaussianBlur(gray, (blur_size, blur_size), 0)

        return gray

    def _clean_mask(self, mask):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=1)

        if self.min_area <= 0:
            return mask

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean = np.zeros_like(mask)

        for contour in contours:
            if cv2.contourArea(contour) >= self.min_area:
                cv2.drawContours(clean, [contour], -1, 255, thickness=cv2.FILLED)

        return clean

    @staticmethod
    def _empty(gray):
        return np.zeros_like(gray, dtype=np.uint8)


def open_video_writer(path, fps, size):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    if not writer.isOpened():
        raise RuntimeError(f"输出视频创建失败: {path}")

    return writer


def make_three_frame_visual(mask):
    visual = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    draw_legend(
        visual,
        [
            ("three-frame diff mask", (255, 255, 255)),
        ],
    )
    return visual


def make_event_black_visual(positive_mask, negative_mask):
    visual = np.zeros((positive_mask.shape[0], positive_mask.shape[1], 3), dtype=np.uint8)
    paint_events(visual, positive_mask, negative_mask)
    draw_legend(
        visual,
        [
            ("positive event: brighter", (0, 0, 255)),
            ("negative event: darker", (255, 0, 0)),
        ],
    )
    return visual


def make_event_rgb_visual(frame, positive_mask, negative_mask, alpha=0.75):
    event_layer = np.zeros_like(frame)
    paint_events(event_layer, positive_mask, negative_mask)

    visual = cv2.addWeighted(frame, 1.0, event_layer, alpha, 0)
    draw_legend(
        visual,
        [
            ("positive event: brighter", (0, 0, 255)),
            ("negative event: darker", (255, 0, 0)),
        ],
    )
    return visual


def paint_events(image, positive_mask, negative_mask):
    image[positive_mask > 0] = (0, 0, 255)
    image[negative_mask > 0] = (255, 0, 0)

    overlap = cv2.bitwise_and(positive_mask, negative_mask)
    image[overlap > 0] = (255, 0, 255)


def draw_legend(frame, items):
    box_w = 420
    box_h = 28 + len(items) * 30
    cv2.rectangle(frame, (20, 20), (20 + box_w, 20 + box_h), (0, 0, 0), thickness=-1)

    for index, (text, color) in enumerate(items):
        y = 52 + index * 30
        cv2.putText(
            frame,
            text,
            (34, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )


def save_sample_once(paths, visuals, frame_id, has_events, saved):
    if saved or frame_id <= 2 or not has_events:
        return saved

    for key, visual in visuals.items():
        cv2.imwrite(paths[key], visual)

    return True


def make_blank_visuals(frame):
    empty_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    return {
        "three_frame": make_three_frame_visual(empty_mask),
        "events_black": make_event_black_visual(empty_mask, empty_mask),
        "events_rgb": make_event_rgb_visual(frame, empty_mask, empty_mask),
    }


def write_visuals(writers, visuals):
    for key, visual in visuals.items():
        writers[key].write(visual)


def process_video(video_path, output_dir, threshold, blur_size, min_area):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"视频打开失败: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    size = (width, height)

    video_paths = {
        "three_frame": os.path.join(output_dir, "three_frame_diff_mask.mp4"),
        "events_black": os.path.join(output_dir, "three_frame_events_black.mp4"),
        "events_rgb": os.path.join(output_dir, "three_frame_events_rgb.mp4"),
    }
    image_paths = {
        "three_frame": os.path.join(output_dir, "three_frame_diff_mask.png"),
        "events_black": os.path.join(output_dir, "three_frame_events_black.png"),
        "events_rgb": os.path.join(output_dir, "three_frame_events_rgb.png"),
    }

    writers = {
        key: open_video_writer(path, fps, size)
        for key, path in video_paths.items()
    }
    differ = ThreeFrameDiffer(
        threshold=threshold,
        blur_size=blur_size,
        min_area=min_area,
    )

    frame_id = 0
    output_frame_id = 0
    sample_saved = False
    first_frame_written = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_id += 1
        result = differ.detect(frame)

        if frame_id == 2 and not first_frame_written:
            first_frame = differ.first_frame()
            if first_frame is not None:
                write_visuals(writers, make_blank_visuals(first_frame))
                output_frame_id += 1
                first_frame_written = True

        if result is None:
            continue

        center_frame, three_frame_mask, positive_mask, negative_mask = result
        visuals = {
            "three_frame": make_three_frame_visual(three_frame_mask),
            "events_black": make_event_black_visual(positive_mask, negative_mask),
            "events_rgb": make_event_rgb_visual(center_frame, positive_mask, negative_mask),
        }

        write_visuals(writers, visuals)
        output_frame_id += 1

        has_events = (
            np.count_nonzero(positive_mask) + np.count_nonzero(negative_mask)
        ) > 0
        sample_saved = save_sample_once(
            image_paths,
            visuals,
            output_frame_id,
            has_events,
            sample_saved,
        )

        if output_frame_id % 30 == 0:
            print(f"three-frame diff processed: {output_frame_id}/{total_frames}")

    last_frame = differ.flush_last_frame()
    if last_frame is not None:
        write_visuals(writers, make_blank_visuals(last_frame))
        output_frame_id += 1

    cap.release()

    for writer in writers.values():
        writer.release()

    print("三帧差图像和视频:")
    print(image_paths["three_frame"])
    print(video_paths["three_frame"])
    print("三帧差后红蓝事件流（黑底）:")
    print(image_paths["events_black"])
    print(video_paths["events_black"])
    print("三帧差后的红蓝事件流（RGB图像上）:")
    print(image_paths["events_rgb"])
    print(video_paths["events_rgb"])


def parse_args():
    parser = argparse.ArgumentParser(description="Three-frame differencing event visualization.")
    parser.add_argument("--video", default=DEFAULT_VIDEO)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument("--blur-size", type=int, default=5)
    parser.add_argument("--min-area", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_video(
        video_path=args.video,
        output_dir=args.output_dir,
        threshold=args.threshold,
        blur_size=args.blur_size,
        min_area=args.min_area,
    )
