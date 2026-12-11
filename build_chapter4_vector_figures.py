#!/usr/bin/env python3
"""Build vector-labelled Chapter 4 figures from prepared real-video panels."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.colors import Color, HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "tmp" / "pdfs" / "chapter4_assets"
OUT = ROOT / "output" / "pdf"
OUT.mkdir(parents=True, exist_ok=True)

SONGTI_PATH = (
    ROOT.parent
    / "overleaf_svg_conversion"
    / "tmp"
    / "pdfs"
    / "SongtiSC-Regular.ttf"
)
TIMES_PATH = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")

pdfmetrics.registerFont(TTFont("SongtiSC", str(SONGTI_PATH)))
pdfmetrics.registerFont(TTFont("TimesNewRoman", str(TIMES_PATH)))


def is_chinese(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def mixed_runs(value: str) -> list[tuple[str, str]]:
    runs: list[tuple[str, str]] = []
    for char in value:
        font = "SongtiSC" if is_chinese(char) else "TimesNewRoman"
        if runs and runs[-1][0] == font:
            runs[-1] = (font, runs[-1][1] + char)
        else:
            runs.append((font, char))
    return runs


def draw_mixed_centered(
    doc: canvas.Canvas,
    center_x: float,
    y: float,
    value: str,
    size: float,
    color=HexColor("#172033"),
) -> None:
    runs = mixed_runs(value)
    width = sum(pdfmetrics.stringWidth(text, font, size) for font, text in runs)
    x = center_x - width / 2
    doc.setFillColor(color)
    for font, text in runs:
        doc.setFont(font, size)
        doc.drawString(x, y, text)
        x += pdfmetrics.stringWidth(text, font, size)


def draw_mixed_left(
    doc: canvas.Canvas,
    x: float,
    y: float,
    value: str,
    size: float,
    color=HexColor("#172033"),
) -> None:
    doc.setFillColor(color)
    for font, text in mixed_runs(value):
        doc.setFont(font, size)
        doc.drawString(x, y, text)
        x += pdfmetrics.stringWidth(text, font, size)


def draw_panel_image(
    doc: canvas.Canvas,
    source: Path,
    x: float,
    y: float,
    width: float,
    height: float,
) -> None:
    doc.setStrokeColor(HexColor("#C7D1DF"))
    doc.setLineWidth(1.5)
    doc.roundRect(x - 2, y - 2, width + 4, height + 4, 6, stroke=1, fill=0)
    doc.drawImage(
        str(source),
        x,
        y,
        width,
        height,
        preserveAspectRatio=False,
        mask="auto",
    )


def draw_arrow(
    doc: canvas.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color=HexColor("#47627A"),
) -> None:
    doc.setStrokeColor(color)
    doc.setFillColor(color)
    doc.setLineWidth(3)
    doc.line(x1, y1, x2, y2)
    angle = 9
    doc.line(x2, y2, x2 - angle, y2 + angle * 0.55)
    doc.line(x2, y2, x2 - angle, y2 - angle * 0.55)


def build_three_frame_figure() -> Path:
    destination = OUT / "fig8_three_frame_event_comparison.pdf"
    page_width, page_height = 1800.0, 990.0
    doc = canvas.Canvas(str(destination), pagesize=(page_width, page_height), pageCompression=1)

    margin = 50.0
    gap = 50.0
    panel_width = (page_width - 2 * margin - 2 * gap) / 3
    panel_height = panel_width * 9 / 16
    xs = [margin + i * (panel_width + gap) for i in range(3)]
    top_y = 590.0
    bottom_y = 155.0

    doc.setFillColor(HexColor("#EDF4FA"))
    doc.roundRect(margin, 925, page_width - 2 * margin, 48, 12, fill=1, stroke=0)
    draw_mixed_centered(doc, page_width / 2, 938, "连续三帧完整画幅RGB输入", 24, HexColor("#24445F"))

    top_sources = [
        ASSETS / "full_frame_0027.jpg",
        ASSETS / "full_frame_0028.jpg",
        ASSETS / "full_frame_0029.jpg",
    ]
    top_labels = [
        "(a) RGB图像 G(t-2)",
        "(b) RGB图像 G(t-1)",
        "(c) 当前RGB图像 G(t)",
    ]
    for x, source, label in zip(xs, top_sources, top_labels):
        draw_panel_image(doc, source, x, top_y, panel_width, panel_height)
        draw_mixed_centered(doc, x + panel_width / 2, top_y - 38, label, 23)

    arrow_y = top_y + panel_height / 2
    draw_arrow(doc, xs[0] + panel_width + 6, arrow_y, xs[1] - 8, arrow_y)
    draw_arrow(doc, xs[1] + panel_width + 6, arrow_y, xs[2] - 8, arrow_y)
    draw_mixed_centered(doc, (xs[0] + panel_width + xs[1]) / 2, arrow_y + 18,
                        "G(t-1)-G(t-2)", 16, HexColor("#47627A"))
    draw_mixed_centered(doc, (xs[1] + panel_width + xs[2]) / 2, arrow_y + 18,
                        "G(t)-G(t-1)", 16, HexColor("#47627A"))

    doc.setFillColor(HexColor("#F1F8F4"))
    doc.roundRect(margin, 492, page_width - 2 * margin, 48, 12, fill=1, stroke=0)
    draw_mixed_centered(
        doc,
        page_width / 2,
        505,
        "完整画幅上的两帧与三帧类事件流",
        24,
        HexColor("#285941"),
    )

    bottom_sources = [
        ASSETS / "full_two_frame_events.png",
        ASSETS / "full_three_frame_events.png",
        ASSETS / "full_three_frame_overlay.jpg",
    ]
    bottom_labels = [
        "(d) 两帧类事件流 E2(t)",
        "(e) 三帧类事件流 E3(t)",
        "(f) E3(t)叠加至 G(t)",
    ]
    bottom_notes = [
        "保留当前时间间隔内的全部变化响应",
        "增加 G(t-2) 的时间一致性约束",
        "在原始画面中保留全部有效事件位置",
    ]
    for x, source, label, note in zip(xs, bottom_sources, bottom_labels, bottom_notes):
        draw_panel_image(doc, source, x, bottom_y, panel_width, panel_height)
        draw_mixed_centered(doc, x + panel_width / 2, bottom_y - 37, label, 23)
        draw_mixed_centered(doc, x + panel_width / 2, bottom_y - 68, note, 18,
                            HexColor("#58677A"))

    legend_y = 511
    doc.setFillColor(HexColor("#E53E3E"))
    doc.circle(page_width - 365, legend_y + 3, 7, fill=1, stroke=0)
    draw_mixed_left(doc, page_width - 348, legend_y - 5, "正事件", 18, HexColor("#3D4652"))
    doc.setFillColor(HexColor("#2358E8"))
    doc.circle(page_width - 245, legend_y + 3, 7, fill=1, stroke=0)
    draw_mixed_left(doc, page_width - 228, legend_y - 5, "负事件", 18, HexColor("#3D4652"))

    doc.showPage()
    doc.save()
    return destination


def _map_box(
    box: tuple[float, float, float, float],
    panel_x: float,
    panel_y: float,
    panel_width: float,
    panel_height: float,
    source_width: float,
    source_height: float,
) -> tuple[float, float, float, float]:
    x, y, width, height = box
    scale_x = panel_width / source_width
    scale_y = panel_height / source_height
    return (
        panel_x + x * scale_x,
        panel_y + (source_height - y - height) * scale_y,
        width * scale_x,
        height * scale_y,
    )


def build_clustering_figure() -> Path:
    destination = OUT / "fig9_event_clustering_experiment.pdf"
    metadata = json.loads((ASSETS / "metadata.json").read_text(encoding="utf-8"))
    source_width, source_height = metadata["crop_size"]
    components = metadata["components"]
    full_width, full_height = metadata["full_size"]
    motion_regions = metadata["motion_regions"]

    page_width, page_height = 2085.0, 820.0
    doc = canvas.Canvas(str(destination), pagesize=(page_width, page_height), pageCompression=1)
    margin = 40.0
    gap = 35.0
    panel_widths = [360.0, 360.0, 620.0, 560.0]
    xs = [margin]
    for panel_width in panel_widths[:-1]:
        xs.append(xs[-1] + panel_width + gap)
    group_y = 235.0
    full_panel_height = panel_widths[2] * full_height / full_width
    local_panel_height = panel_widths[0] * source_height / source_width
    local_y = group_y + (full_panel_height - local_panel_height) / 2

    doc.setFillColor(HexColor("#F4F7FB"))
    doc.roundRect(margin, 750, page_width - 2 * margin, 46, 12, fill=1, stroke=0)
    draw_mixed_centered(
        doc,
        page_width / 2,
        762,
        "事件分量聚类与多运动区域选择实验",
        23,
        HexColor("#263A52"),
    )

    for x in xs[:2]:
        draw_panel_image(
            doc,
            ASSETS / "three_frame_overlay.jpg",
            x,
            local_y,
            panel_widths[0],
            local_panel_height,
        )
    draw_panel_image(
        doc,
        ASSETS / "full_candidate_event_overlay.jpg",
        xs[2],
        group_y,
        panel_widths[2],
        full_panel_height,
    )

    palette = ["#FF5A5F", "#00A6ED", "#F6AE2D", "#7A5AF8", "#00A878", "#E457B4"]
    for index, component in enumerate(components, start=1):
        box = (
            float(component["x"]),
            float(component["y"]),
            float(component["width"]),
            float(component["height"]),
        )
        x, y, width, height = _map_box(
            box,
            xs[0],
            local_y,
            panel_widths[0],
            local_panel_height,
            source_width,
            source_height,
        )
        color = HexColor(palette[(index - 1) % len(palette)])
        doc.setStrokeColor(color)
        doc.setFillColor(color)
        doc.setLineWidth(3)
        doc.rect(x, y, width, height, fill=0, stroke=1)
        doc.setFont("TimesNewRoman", 15)
        doc.drawString(
            x + 2,
            min(local_y + local_panel_height - 16, y + height + 4),
            f"C{index}",
        )

    center_x = sum(float(item["center_x"]) * float(item["area"]) for item in components)
    center_y = sum(float(item["center_y"]) * float(item["area"]) for item in components)
    total_area = sum(float(item["area"]) for item in components)
    center_x /= total_area
    center_y /= total_area
    mapped_center = _map_box(
        (center_x, center_y, 0, 0),
        xs[1],
        local_y,
        panel_widths[1],
        local_panel_height,
        source_width,
        source_height,
    )
    doc.setDash(7, 5)
    doc.setStrokeColor(HexColor("#F39C34"))
    doc.setLineWidth(2.4)
    for component in components:
        mapped = _map_box(
            (float(component["center_x"]), float(component["center_y"]), 0, 0),
            xs[1],
            local_y,
            panel_widths[1],
            local_panel_height,
            source_width,
            source_height,
        )
        doc.line(mapped[0], mapped[1], mapped_center[0], mapped_center[1])
    union = metadata["event_union"]
    ux, uy, uw, uh = _map_box(
        (
            float(union["x1"]),
            float(union["y1"]),
            float(union["x2"] - union["x1"]),
            float(union["y2"] - union["y1"]),
        ),
        xs[1],
        local_y,
        panel_widths[1],
        local_panel_height,
        source_width,
        source_height,
    )
    doc.roundRect(ux, uy, uw, uh, 8, fill=0, stroke=1)
    doc.setDash()
    doc.setFillColor(HexColor("#F39C34"))
    doc.circle(mapped_center[0], mapped_center[1], 6, fill=1, stroke=0)

    region_colors = ["#00A878", "#E45756", "#2E6DE6", "#F39C34"]
    for index, region in enumerate(motion_regions, start=1):
        rx, ry, rw, rh = _map_box(
            (
                float(region["x1"]),
                float(region["y1"]),
                float(region["x2"] - region["x1"]),
                float(region["y2"] - region["y1"]),
            ),
            xs[2],
            group_y,
            panel_widths[2],
            full_panel_height,
            full_width,
            full_height,
        )
        color = HexColor(region_colors[(index - 1) % len(region_colors)])
        doc.setStrokeColor(color)
        doc.setLineWidth(4)
        doc.rect(rx, ry, rw, rh, fill=0, stroke=1)
        doc.setFillColor(color)
        doc.roundRect(rx, ry + rh - 24, 42, 24, 4, fill=1, stroke=0)
        doc.setFillColor(HexColor("#FFFFFF"))
        doc.setFont("TimesNewRoman", 16)
        doc.drawString(rx + 7, ry + rh - 18, f"R{index}")

    tile_gap = 10.0
    grid_height = full_panel_height
    tile_size = (grid_height - tile_gap) / 2
    grid_width = tile_size * 2 + tile_gap
    grid_x = xs[3] + (panel_widths[3] - grid_width) / 2
    for index, region in enumerate(motion_regions, start=1):
        row = (index - 1) // 2
        column = (index - 1) % 2
        tile_x = grid_x + column * (tile_size + tile_gap)
        tile_y = group_y + (1 - row) * (tile_size + tile_gap)
        draw_panel_image(
            doc,
            ASSETS / f"motion_roi_{index}.jpg",
            tile_x,
            tile_y,
            tile_size,
            tile_size,
        )
        color = HexColor(region_colors[(index - 1) % len(region_colors)])
        doc.setStrokeColor(color)
        doc.setLineWidth(3)
        doc.rect(tile_x, tile_y, tile_size, tile_size, fill=0, stroke=1)
        doc.setFillColor(color)
        doc.roundRect(
            tile_x + 5,
            tile_y + tile_size - 29,
            43,
            24,
            4,
            fill=1,
            stroke=0,
        )
        doc.setFillColor(HexColor("#FFFFFF"))
        doc.setFont("TimesNewRoman", 16)
        doc.drawString(tile_x + 12, tile_y + tile_size - 23, f"R{index}")

    arrow_y = group_y + full_panel_height / 2
    for index in range(3):
        draw_arrow(
            doc,
            xs[index] + panel_widths[index] + 7,
            arrow_y,
            xs[index + 1] - 9,
            arrow_y,
            HexColor("#536B80"),
        )

    labels = [
        f"(a) 聚类前：{metadata['component_count']}个连通分量",
        "(b) 聚类后：形成1个物体级事件簇",
        "(c) 完整画幅事件流与运动区域选择",
        "(d) 候选区域RGB裁剪结果",
    ]
    notes = [
        "分量直接成框会切分同一无人机",
        "联合外接区域覆盖机体、旋翼及事件响应",
        "候选框覆盖全部有效事件并尽量互不重叠",
        "按R1至R4顺序反复调用局部检测器",
    ]
    for x, panel_width, label, note in zip(xs, panel_widths, labels, notes):
        draw_mixed_centered(doc, x + panel_width / 2, 130, label, 21)
        draw_mixed_centered(doc, x + panel_width / 2, 92, note, 16,
                            HexColor("#5B6675"))

    doc.showPage()
    doc.save()
    return destination


def main() -> None:
    outputs = [build_three_frame_figure(), build_clustering_figure()]
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
