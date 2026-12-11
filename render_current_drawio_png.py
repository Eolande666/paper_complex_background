#!/usr/bin/env python3
"""Render the current uncompressed Draw.io system diagram to a PNG locally.

The renderer intentionally covers the small subset of Draw.io styles used by
the system flowchart (rounded rectangles, text, images, a hexagon and
orthogonal connectors). This keeps the user's diagram and embedded imagery on
the local machine while producing a convenient raster preview.
"""

from __future__ import annotations

import base64
import html
import io
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "output" / "system_flowchart" / "system_flowchart_with_images.drawio"
OUTPUT = ROOT / "output" / "system_flowchart" / "system_flowchart_with_images.png"
SCALE = 2
REGULAR_FONT_PATH = Path("/System/Library/Fonts/STHeiti Light.ttc")
BOLD_FONT_PATH = Path("/System/Library/Fonts/STHeiti Medium.ttc")


def parse_style(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    image_match = re.search(
        r"(?:^|;)image=(data:image/[^;]+;base64,[A-Za-z0-9+/=]+)(?:;|$)", text
    )
    if image_match:
        result["image"] = image_match.group(1)
        text = text[: image_match.start()] + ";" + text[image_match.end() :]
    for item in text.split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            result[key] = value
    return result


def color(value: str | None, default: str = "#000000") -> str:
    if not value or value == "none":
        return default
    return value


def geom(cell: ET.Element) -> tuple[float, float, float, float]:
    node = cell.find("mxGeometry")
    if node is None:
        return 0, 0, 0, 0
    return tuple(float(node.get(k, "0")) for k in ("x", "y", "width", "height"))


def scaled_box(box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x, y, w, h = box
    return tuple(round(v * SCALE) for v in (x, y, x + w, y + h))


def font(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = BOLD_FONT_PATH if bold else REGULAR_FONT_PATH
    if path.exists():
        return ImageFont.truetype(str(path), max(1, round(size * SCALE)))
    return ImageFont.load_default()


def clean_text(value: str) -> list[str]:
    value = re.sub(r"(?i)<br\s*/?>", "\n", value)
    value = re.sub(r"(?i)</div>|</p>", "\n", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = html.unescape(value).replace("\xa0", " ")
    return [line.strip() for line in value.splitlines() if line.strip()]


def dashed_line(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], fill: str,
                width: int, dash: float = 12, gap: float = 10) -> None:
    dash *= SCALE
    gap *= SCALE
    points = [(x * SCALE, y * SCALE) for x, y in points]
    for start, end in zip(points, points[1:]):
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        if length == 0:
            continue
        ux, uy = dx / length, dy / length
        position = 0.0
        while position < length:
            finish = min(length, position + dash)
            draw.line(
                (start[0] + ux * position, start[1] + uy * position,
                 start[0] + ux * finish, start[1] + uy * finish),
                fill=fill, width=width,
            )
            position += dash + gap


def draw_shadow(canvas: Image.Image, box: tuple[float, float, float, float], radius: float) -> None:
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x1, y1, x2, y2 = scaled_box(box)
    d.rounded_rectangle((x1, y1 + 6 * SCALE, x2, y2 + 6 * SCALE),
                        radius=round(radius * SCALE), fill=(15, 23, 42, 28))
    canvas.alpha_composite(layer.filter(ImageFilter.GaussianBlur(7 * SCALE)))


def draw_rect(canvas: Image.Image, cell: ET.Element, styles: dict[str, str]) -> None:
    box = geom(cell)
    x1, y1, x2, y2 = scaled_box(box)
    w, h = box[2], box[3]
    rounded = styles.get("rounded") == "1"
    arc = float(styles.get("arcSize", "0"))
    radius = min(w, h) * arc / 200 if rounded else 0
    fill = styles.get("fillColor", "none")
    stroke = styles.get("strokeColor", "none")
    stroke_w = max(1, round(float(styles.get("strokeWidth", "1")) * SCALE))
    if styles.get("shadow") == "1":
        draw_shadow(canvas, box, radius)
    d = ImageDraw.Draw(canvas)
    fill_arg = None if fill == "none" else fill
    if rounded:
        d.rounded_rectangle((x1, y1, x2, y2), radius=round(radius * SCALE), fill=fill_arg)
    else:
        d.rectangle((x1, y1, x2, y2), fill=fill_arg)
    if stroke != "none":
        if styles.get("dashed") == "1":
            pts = [(box[0], box[1]), (box[0] + w, box[1]), (box[0] + w, box[1] + h),
                   (box[0], box[1] + h), (box[0], box[1])]
            dashed_line(d, pts, stroke, stroke_w, 10, 8)
        elif rounded:
            d.rounded_rectangle((x1, y1, x2, y2), radius=round(radius * SCALE),
                                outline=stroke, width=stroke_w)
        else:
            d.rectangle((x1, y1, x2, y2), outline=stroke, width=stroke_w)


def draw_hexagon(canvas: Image.Image, cell: ET.Element, styles: dict[str, str]) -> None:
    x, y, w, h = geom(cell)
    if styles.get("shadow") == "1":
        draw_shadow(canvas, (x, y, w, h), 8)
    inset = min(w * 0.16, h * 0.25)
    pts = [(x + inset, y), (x + w - inset, y), (x + w, y + h / 2),
           (x + w - inset, y + h), (x + inset, y + h), (x, y + h / 2)]
    pts_s = [(round(px * SCALE), round(py * SCALE)) for px, py in pts]
    d = ImageDraw.Draw(canvas)
    d.polygon(pts_s, fill=color(styles.get("fillColor"), "#ffffff"))
    d.line(pts_s + [pts_s[0]], fill=color(styles.get("strokeColor"), "#000000"),
           width=max(1, round(float(styles.get("strokeWidth", "1")) * SCALE)), joint="curve")


def draw_image(canvas: Image.Image, cell: ET.Element, styles: dict[str, str]) -> None:
    uri = styles.get("image", "")
    if not uri.startswith("data:image/") or "," not in uri:
        return
    raw = base64.b64decode(uri.split(",", 1)[1])
    with Image.open(io.BytesIO(raw)) as source:
        source = source.convert("RGB")
        x1, y1, x2, y2 = scaled_box(geom(cell))
        fitted = source.resize((x2 - x1, y2 - y1), Image.Resampling.LANCZOS).convert("RGBA")
        mask = Image.new("L", fitted.size, 0)
        md = ImageDraw.Draw(mask)
        md.rounded_rectangle((0, 0, fitted.width - 1, fitted.height - 1), radius=8 * SCALE, fill=255)
        canvas.paste(fitted, (x1, y1), mask)
        stroke = styles.get("strokeColor", "none")
        if stroke != "none":
            ImageDraw.Draw(canvas).rounded_rectangle(
                (x1, y1, x2, y2), radius=8 * SCALE, outline=stroke,
                width=max(1, round(float(styles.get("strokeWidth", "1")) * SCALE)),
            )


def text_size(draw: ImageDraw.ImageDraw, text: str, fnt: ImageFont.FreeTypeFont) -> tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=fnt)
    return right - left, bottom - top


def draw_text(canvas: Image.Image, cell: ET.Element, styles: dict[str, str]) -> None:
    lines = clean_text(cell.get("value", ""))
    if not lines:
        return
    x, y, w, h = geom(cell)
    size = float(styles.get("fontSize", "12"))
    bold = styles.get("fontStyle", "0") in {"1", "3", "5", "7"}
    fnt = font(size, bold)
    d = ImageDraw.Draw(canvas)
    line_gap = round(size * 1.28 * SCALE)
    total_h = line_gap * len(lines)
    base_y = round((y + h / 2) * SCALE - total_h / 2)
    align = styles.get("align", "center")
    fill = color(styles.get("fontColor"), "#172033")
    for i, line in enumerate(lines):
        tw, th = text_size(d, line, fnt)
        if align == "left":
            tx = round(x * SCALE)
            anchor = "lt"
        elif align == "right":
            tx = round((x + w) * SCALE)
            anchor = "rt"
        else:
            tx = round((x + w / 2) * SCALE)
            anchor = "mt"
        ty = base_y + i * line_gap + max(0, (line_gap - th) // 2)
        d.text((tx, ty), line, font=fnt, fill=fill, anchor=anchor)


def boundary_anchor(box: tuple[float, float, float, float], toward: tuple[float, float],
                    forced: tuple[float, float] | None = None) -> tuple[float, float]:
    x, y, w, h = box
    if forced is not None:
        return x + w * forced[0], y + h * forced[1]
    cx, cy = x + w / 2, y + h / 2
    dx, dy = toward[0] - cx, toward[1] - cy
    if abs(dx) / max(w, 1) >= abs(dy) / max(h, 1):
        return (x + w if dx >= 0 else x, cy)
    return (cx, y + h if dy >= 0 else y)


def arrow_head(draw: ImageDraw.ImageDraw, start: tuple[float, float], end: tuple[float, float],
               fill: str) -> None:
    sx, sy = start[0] * SCALE, start[1] * SCALE
    ex, ey = end[0] * SCALE, end[1] * SCALE
    dx, dy = ex - sx, ey - sy
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = (ex, ey)
    base = (ex - ux * 15 * SCALE, ey - uy * 15 * SCALE)
    pts = [tip, (base[0] + px * 7 * SCALE, base[1] + py * 7 * SCALE),
           (base[0] - px * 7 * SCALE, base[1] - py * 7 * SCALE)]
    draw.polygon(pts, fill=fill)


def orthogonal_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Insert right-angle bends wherever a Draw.io waypoint is diagonal."""
    if not points:
        return []
    result = [points[0]]
    for point in points[1:]:
        previous = result[-1]
        if previous[0] != point[0] and previous[1] != point[1]:
            result.append((point[0], previous[1]))
        if result[-1] != point:
            result.append(point)
    return result


def draw_edge(canvas: Image.Image, cell: ET.Element, cells: dict[str, ET.Element]) -> None:
    source = cells.get(cell.get("source", ""))
    target = cells.get(cell.get("target", ""))
    if source is None or target is None:
        return
    styles = parse_style(cell.get("style", ""))
    g = cell.find("mxGeometry")
    waypoints: list[tuple[float, float]] = []
    if g is not None:
        arr = g.find("Array[@as='points']")
        if arr is not None:
            waypoints = [(float(p.get("x", "0")), float(p.get("y", "0"))) for p in arr]
    sbox, tbox = geom(source), geom(target)
    sc = (sbox[0] + sbox[2] / 2, sbox[1] + sbox[3] / 2)
    tc = (tbox[0] + tbox[2] / 2, tbox[1] + tbox[3] / 2)
    exit_forced = None
    entry_forced = None
    if "exitX" in styles and "exitY" in styles:
        exit_forced = (float(styles["exitX"]), float(styles["exitY"]))
    if "entryX" in styles and "entryY" in styles:
        entry_forced = (float(styles["entryX"]), float(styles["entryY"]))
    first = waypoints[0] if waypoints else tc
    last = waypoints[-1] if waypoints else sc
    start = boundary_anchor(sbox, first, exit_forced)
    end = boundary_anchor(tbox, last, entry_forced)
    if waypoints:
        points = [start, *waypoints, end]
    elif abs(tc[0] - sc[0]) >= abs(tc[1] - sc[1]):
        points = [start, end]
    else:
        middle_y = (start[1] + end[1]) / 2
        points = [start, (start[0], middle_y), (end[0], middle_y), end]
    points = orthogonal_points(points)
    stroke = color(styles.get("strokeColor"), "#334155")
    width = max(2, round(float(styles.get("strokeWidth", "2")) * SCALE))
    d = ImageDraw.Draw(canvas)
    if styles.get("dashed") == "1":
        dashed_line(d, points, stroke, width, 8, 6)
    else:
        d.line([(round(x * SCALE), round(y * SCALE)) for x, y in points],
               fill=stroke, width=width, joint="curve")
    if styles.get("endArrow", "block") != "none" and len(points) >= 2:
        arrow_head(d, points[-2], points[-1], stroke)


def main() -> None:
    tree = ET.parse(INPUT)
    model = tree.getroot().find(".//mxGraphModel")
    if model is None:
        raise RuntimeError("mxGraphModel not found")
    width = int(float(model.get("pageWidth", "2200")))
    height = int(float(model.get("pageHeight", "1300")))
    canvas = Image.new("RGBA", (width * SCALE, height * SCALE), "#F8FAFC")
    cells = {c.get("id", ""): c for c in model.iter("mxCell")}
    vertices = [c for c in cells.values() if c.get("vertex") == "1"]
    edges = [c for c in cells.values() if c.get("edge") == "1"]

    for c in vertices:
        if c.get("id") in {"canvas", "zone-offline", "zone-online"}:
            draw_rect(canvas, c, parse_style(c.get("style", "")))
    heading = ImageDraw.Draw(canvas)
    heading.text(
        (width * SCALE // 2, 24 * SCALE),
        "基于类事件流与在线学习的输电通道无人机监测系统总体框架",
        font=font(42, True), fill="#172033", anchor="mt",
    )
    heading.text(
        (width * SCALE // 2, 82 * SCALE),
        "离线场景自适应数据构建，在线类事件流驱动检测",
        font=font(20), fill="#64748B", anchor="mt",
    )
    for c in edges:
        draw_edge(canvas, c, cells)
    for c in vertices:
        styles = parse_style(c.get("style", ""))
        if c.get("id") in {"canvas", "zone-offline", "zone-online"}:
            continue
        if styles.get("shape") == "image" or styles.get("text") == "1" or styles.get("strokeColor") == "none" and styles.get("fillColor") == "none":
            continue
        if styles.get("shape") == "hexagon":
            draw_hexagon(canvas, c, styles)
        else:
            draw_rect(canvas, c, styles)
    for c in vertices:
        styles = parse_style(c.get("style", ""))
        if styles.get("shape") == "image":
            draw_image(canvas, c, styles)
    for c in vertices:
        if c.get("value") and c.get("id") != "subtitle":
            draw_text(canvas, c, parse_style(c.get("style", "")))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    final = canvas.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    final.save(OUTPUT, "PNG", optimize=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
