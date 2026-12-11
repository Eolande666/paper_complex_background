#!/usr/bin/env python3
"""Small local GUI for correcting the generated video pre-annotations.

Mouse:
  Left-drag     replace/create the current frame's drone box
  Two left taps first corner, then opposite corner (trackpad-friendly)
  Right-click   delete the current frame's box

Keys:
  A/D           previous/next frame
  J/L           previous/next 10 frames
  Space         play/pause
  N             jump to next frame marked as needing review
  K             approve current box without changing it
  I             interpolate from the previous manually edited frame to current
  X             delete current box (confirmed negative frame)
  S             save
  Q or Esc      save and quit
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2


PROJECT = Path("/Users/eolande/vscode_project/paper_complex_background")
VIDEO = PROJECT / "input/recording_20260513_dianwangshipai.avi"
ROOT = PROJECT / "annotations/original_video_prelabels"
CSV_PATH = ROOT / "annotations.csv"
LABEL_DIR = ROOT / "labels"
WINDOW = "Drone annotation review"


@dataclass
class Annotation:
    frame_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    source: str
    needs_review: bool


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def load_annotations() -> dict[int, Annotation]:
    annotations = {}
    for row in csv.DictReader(CSV_PATH.open(encoding="utf-8")):
        item = Annotation(
            frame_index=int(row["frame_index"]),
            x1=float(row["x1"]),
            y1=float(row["y1"]),
            x2=float(row["x2"]),
            y2=float(row["y2"]),
            confidence=float(row["confidence"] or 1.0),
            source=row["source"],
            needs_review=parse_bool(row["needs_review"]),
        )
        annotations[item.frame_index] = item
    return annotations


def save_annotations(
    annotations: dict[int, Annotation], frame_count: int, width: int, height: int
) -> None:
    with CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        fields = list(asdict(next(iter(annotations.values())))) if annotations else [
            "frame_index", "x1", "y1", "x2", "y2", "confidence", "source", "needs_review"
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for frame_index in sorted(annotations):
            writer.writerow(asdict(annotations[frame_index]))

    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    for frame_index in range(frame_count):
        path = LABEL_DIR / f"frame_{frame_index:06d}.txt"
        item = annotations.get(frame_index)
        if item is None:
            path.write_text("")
            continue
        xc = ((item.x1 + item.x2) / 2) / width
        yc = ((item.y1 + item.y2) / 2) / height
        bw = (item.x2 - item.x1) / width
        bh = (item.y2 - item.y1) / height
        path.write_text(f"0 {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}\n")
    print(f"saved {len(annotations)} annotated frames to {CSV_PATH}")


def main() -> None:
    annotations = load_annotations()
    capture = cv2.VideoCapture(str(VIDEO))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    display_width = min(1600, width)
    display_height = round(height * display_width / width)
    scale_x = width / display_width
    scale_y = height / display_height

    state = {
        "frame": 0,
        "playing": False,
        "drag_start": None,
        "drag_end": None,
        "click_anchor": None,
        "dirty": False,
    }

    def set_box(frame_index: int, p1: tuple[int, int], p2: tuple[int, int]) -> None:
        x1, x2 = sorted((p1[0] * scale_x, p2[0] * scale_x))
        y1, y2 = sorted((p1[1] * scale_y, p2[1] * scale_y))
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        annotations[frame_index] = Annotation(
            frame_index=frame_index,
            x1=max(0.0, x1),
            y1=max(0.0, y1),
            x2=min(float(width), x2),
            y2=min(float(height), y2),
            confidence=1.0,
            source="manual",
            needs_review=False,
        )
        state["dirty"] = True
        print(
            f"frame {frame_index}: manual box set "
            f"({x1:.0f}, {y1:.0f})-({x2:.0f}, {y2:.0f}); status=APPROVED",
            flush=True,
        )

    def mouse(event: int, x: int, y: int, flags: int, userdata) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag_start"] = (x, y)
            state["drag_end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["drag_start"] is not None:
            state["drag_end"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drag_start"] is not None:
            start = state["drag_start"]
            moved = abs(x - start[0]) >= 5 or abs(y - start[1]) >= 5
            if moved:
                # Conventional mouse/trackpad press-and-drag.
                set_box(state["frame"], start, (x, y))
                state["click_anchor"] = None
            elif state["click_anchor"] is None:
                # A normal trackpad tap has no held-button movement.  Keep its
                # position as corner one and wait for a second tap.
                state["click_anchor"] = (x, y)
                print(
                    f"frame {state['frame']}: corner 1 set at display ({x}, {y}); "
                    "tap the opposite corner",
                    flush=True,
                )
            else:
                # Second tap supplies the opposite corner.
                set_box(state["frame"], state["click_anchor"], (x, y))
                state["click_anchor"] = None
            state["drag_start"] = None
            state["drag_end"] = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            annotations.pop(state["frame"], None)
            state["dirty"] = True

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, display_width, display_height)
    cv2.setMouseCallback(WINDOW, mouse)

    try:
        while True:
            capture.set(cv2.CAP_PROP_POS_FRAMES, state["frame"])
            ok, frame = capture.read()
            if not ok:
                state["frame"] = max(0, state["frame"] - 1)
                continue
            view = cv2.resize(frame, (display_width, display_height), interpolation=cv2.INTER_AREA)
            item = annotations.get(state["frame"])
            if item is not None:
                color = (0, 165, 255) if item.needs_review else (0, 255, 0)
                status = "PENDING" if item.needs_review else "APPROVED"
                p1 = (round(item.x1 / scale_x), round(item.y1 / scale_y))
                p2 = (round(item.x2 / scale_x), round(item.y2 / scale_y))
                cv2.rectangle(view, p1, p2, color, 3)
                cv2.putText(
                    view,
                    f"drone | {item.source} | {status}",
                    (p1[0], max(28, p1[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.72,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            if state["drag_start"] and state["drag_end"]:
                cv2.rectangle(view, state["drag_start"], state["drag_end"], (255, 255, 0), 2)
            elif state["click_anchor"] is not None:
                anchor = state["click_anchor"]
                cv2.drawMarker(
                    view,
                    anchor,
                    (255, 255, 0),
                    cv2.MARKER_CROSS,
                    24,
                    2,
                )
                cv2.putText(
                    view,
                    "corner 1 set - tap opposite corner",
                    (min(display_width - 360, anchor[0] + 12), max(55, anchor[1] - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
            pending = sum(item.needs_review for item in annotations.values())
            text = (
                f"frame {state['frame']}/{frame_count - 1}  pending={pending}  "
                "A/D +-1  N next-review  two taps or drag=box  X delete  K approve  I interpolate  S save  Q quit"
            )
            cv2.rectangle(view, (0, 0), (display_width, 40), (0, 0, 0), -1)
            cv2.putText(view, text, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, view)

            # A zero delay blocks forever inside waitKeyEx.  On macOS/Cocoa
            # that prevented the view from being redrawn after trackpad mouse
            # callbacks, making a successfully registered corner look ignored.
            delay = max(1, round(1000 / fps)) if state["playing"] else 30
            key = cv2.waitKeyEx(delay)
            if key in (27, ord("q"), ord("Q")):
                break
            if key == ord(" "):
                state["playing"] = not state["playing"]
            elif key in (ord("a"), ord("A")):
                state["frame"] = max(0, state["frame"] - 1)
            elif key in (ord("d"), ord("D")):
                state["frame"] = min(frame_count - 1, state["frame"] + 1)
            elif key in (ord("j"), ord("J")):
                state["frame"] = max(0, state["frame"] - 10)
            elif key in (ord("l"), ord("L")):
                state["frame"] = min(frame_count - 1, state["frame"] + 10)
            elif key in (ord("x"), ord("X")):
                annotations.pop(state["frame"], None)
                state["dirty"] = True
            elif key in (ord("k"), ord("K")) and item is not None:
                item.needs_review = False
                if item.source != "manual":
                    item.source = "manual_approved"
                state["dirty"] = True
            elif key in (ord("n"), ord("N")):
                candidates = [i for i, annotation in annotations.items() if i > state["frame"] and annotation.needs_review]
                state["frame"] = min(candidates) if candidates else state["frame"]
            elif key in (ord("i"), ord("I")) and item is not None and item.source == "manual":
                previous = [i for i, annotation in annotations.items() if i < state["frame"] and annotation.source == "manual"]
                if previous:
                    start_index = max(previous)
                    start = annotations[start_index]
                    end = item
                    for frame_index in range(start_index + 1, state["frame"]):
                        ratio = (frame_index - start_index) / (state["frame"] - start_index)
                        coords = [
                            getattr(start, name) + ratio * (getattr(end, name) - getattr(start, name))
                            for name in ("x1", "y1", "x2", "y2")
                        ]
                        annotations[frame_index] = Annotation(
                            frame_index, *coords, 1.0, "manual_interpolation", False
                        )
                    state["dirty"] = True
            elif key in (ord("s"), ord("S")):
                save_annotations(annotations, frame_count, width, height)
                state["dirty"] = False
            elif state["playing"] and key == -1:
                state["frame"] = min(frame_count - 1, state["frame"] + 1)
    finally:
        save_annotations(annotations, frame_count, width, height)
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
