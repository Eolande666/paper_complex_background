#!/usr/bin/env python3
"""Create an editable diagrams.net/Draw.io version of the system framework."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import xml.etree.ElementTree as ET

import render_system_flowchart as assets


OUT_PATH = assets.OUT_DIR / "system_flowchart.drawio"


def geometry(cell: ET.Element, x: float, y: float, w: float, h: float, *, relative: bool = False) -> ET.Element:
    attrs = {"as": "geometry"}
    if relative:
        attrs["relative"] = "1"
    else:
        attrs.update({"x": str(x), "y": str(y), "width": str(w), "height": str(h)})
    return ET.SubElement(cell, "mxGeometry", attrs)


class Diagram:
    def __init__(self) -> None:
        modified = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        self.mxfile = ET.Element(
            "mxfile",
            {
                "host": "Electron",
                "modified": modified,
                "agent": "Codex",
                "version": "24.7.17",
                "type": "device",
                "compressed": "false",
            },
        )
        page = ET.SubElement(self.mxfile, "diagram", {"id": "system-flowchart", "name": "系统总体框架"})
        self.model = ET.SubElement(
            page,
            "mxGraphModel",
            {
                "dx": "2200",
                "dy": "1300",
                "grid": "1",
                "gridSize": "10",
                "guides": "1",
                "tooltips": "1",
                "connect": "1",
                "arrows": "1",
                "fold": "1",
                "page": "1",
                "pageScale": "1",
                "pageWidth": "2200",
                "pageHeight": "1300",
                "math": "0",
                "shadow": "0",
            },
        )
        self.root = ET.SubElement(self.model, "root")
        ET.SubElement(self.root, "mxCell", {"id": "0"})
        ET.SubElement(self.root, "mxCell", {"id": "1", "parent": "0"})

    def vertex(self, cell_id: str, x: float, y: float, w: float, h: float, style: str, value: str = "", parent: str = "1") -> ET.Element:
        cell = ET.SubElement(
            self.root,
            "mxCell",
            {"id": cell_id, "value": value, "style": style, "vertex": "1", "parent": parent},
        )
        geometry(cell, x, y, w, h)
        return cell

    def text(self, cell_id: str, x: float, y: float, w: float, h: float, value: str, *, size: int = 20,
             color: str = "#172033", bold: bool = False, align: str = "left", valign: str = "middle") -> ET.Element:
        style = (
            "text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;overflow=hidden;"
            f"align={align};verticalAlign={valign};fontFamily=PingFang SC;fontSize={size};"
            f"fontColor={color};fontStyle={1 if bold else 0};spacing=0;"
        )
        return self.vertex(cell_id, x, y, w, h, style, value)

    def edge(self, cell_id: str, source: str, target: str, *, color: str = "#334155", width: int = 4,
             dashed: bool = False, points: list[tuple[float, float]] | None = None) -> ET.Element:
        style = (
            "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;html=1;"
            f"endArrow=block;endFill=1;strokeColor={color};strokeWidth={width};"
            f"dashed={1 if dashed else 0};dashPattern=8 6;"
        )
        cell = ET.SubElement(
            self.root,
            "mxCell",
            {"id": cell_id, "value": "", "style": style, "edge": "1", "parent": "1", "source": source, "target": target},
        )
        geo = geometry(cell, 0, 0, 0, 0, relative=True)
        if points:
            array = ET.SubElement(geo, "Array", {"as": "points"})
            for x, y in points:
                ET.SubElement(array, "mxPoint", {"x": str(x), "y": str(y)})
        return cell

    def card(self, card_id: str, x: int, y: int, w: int, h: int, title: str, subtitle: str,
             image_uri: str, accent: str) -> None:
        self.vertex(
            card_id,
            x, y, w, h,
            "rounded=1;whiteSpace=wrap;html=1;arcSize=12;fillColor=#FFFFFF;strokeColor=#D6DEE8;"
            "strokeWidth=2;shadow=1;",
        )
        self.vertex(
            f"{card_id}-accent",
            x, y, 8, h,
            f"rounded=1;arcSize=50;fillColor={accent};strokeColor=none;",
        )
        self.text(f"{card_id}-title", x + 24, y + 10, w - 42, 36, title, size=23, bold=True)
        self.vertex(
            f"{card_id}-image",
            x + 18, y + 56, w - 36, h - 102,
            "shape=image;html=1;imageAspect=0;aspect=fixed;strokeColor=#D9E2EC;strokeWidth=1;"
            f"image={image_uri};",
        )
        self.text(f"{card_id}-subtitle", x + 24, y + h - 37, w - 44, 27, subtitle, size=17, color="#526175")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        ET.indent(self.mxfile, space="  ")
        ET.ElementTree(self.mxfile).write(path, encoding="utf-8", xml_declaration=True)


def build() -> Diagram:
    background = assets.data_uri(
        assets.fit(assets.load_rgb(assets.ROOT / "overleaf_small_target_revision" / "pure_background.png"),
                   (698, 296), (0.56, 0.54))
    )
    foreground = assets.data_uri(assets.fit(assets.crop_poisson_panel(0), (698, 296), (0.5, 0.43)))
    fused = assets.data_uri(assets.fit(assets.crop_poisson_panel(4), (784, 296), (0.5, 0.52)))
    samples = assets.data_uri(
        assets.fit(assets.load_rgb(assets.ROOT / "overleaf_small_target_revision" / "possion_result.jpg"),
                   (698, 296))
    )
    schematic = assets.data_uri(
        assets.fit(assets.load_rgb(assets.ROOT.parent / "poisson_image_editing" / "event_rgb_geometry_edited_v2.png"),
                   (468, 140), (0.54, 0.5)),
        80,
    )
    rgb_strip = assets.data_uri(assets.make_rgb_strip(), 84)
    local_rgb = assets.data_uri(assets.fit(assets.make_frame_crop(4), (580, 316), (0.44, 0.5)), 86)
    frame_diff = assets.data_uri(
        assets.fit(assets.event_asset("choice_04_frame_0004_three_frame_diff_mask.png"), (528, 296)), 86
    )
    polarity = assets.data_uri(
        assets.fit(assets.event_asset("choice_04_frame_0004_events_black.png"), (628, 296)), 88
    )
    event_overlay = assets.data_uri(
        assets.fit(assets.event_asset("choice_04_frame_0004_events_rgb.png"), (580, 316), (0.45, 0.5)), 86
    )
    detection = assets.data_uri(assets.fit(assets.make_detection_crop(), (496, 316), (0.44, 0.5)), 86)

    d = Diagram()
    d.vertex("canvas", 0, 0, 2200, 1300, "rounded=0;fillColor=#F8FAFC;strokeColor=none;")
    d.vertex(
        "zone-offline", 44, 142, 946, 1078,
        "rounded=1;arcSize=5;fillColor=#EFF6FF;strokeColor=#2563EB;strokeWidth=3;dashed=1;dashPattern=8 6;",
    )
    d.vertex(
        "zone-online", 1015, 142, 1141, 1078,
        "rounded=1;arcSize=5;fillColor=#F0FDF4;strokeColor=#3F7F55;strokeWidth=3;dashed=1;dashPattern=8 6;",
    )

    # Connectors are kept behind the editable cards.
    d.edge("edge-bg-fusion", "card-bg", "card-fused", points=[(275, 542), (516, 542)])
    d.edge("edge-fg-fusion", "card-fg", "card-fused", points=[(757, 542), (516, 542)])
    d.edge("edge-fusion-data", "card-fused", "card-data", points=[(516, 862), (274, 862)])
    d.edge("edge-data-model", "card-data", "model", color="#2563EB")
    d.edge("edge-rgb-diff", "card-rgb", "card-diff")
    d.edge("edge-diff-event", "card-diff", "card-event")
    d.edge("edge-event-roi", "card-event", "card-roi", points=[(1939, 562), (1215, 562)])
    d.edge("edge-roi-local", "card-roi", "card-local")
    d.edge("edge-local-result", "card-local", "card-result")
    d.edge(
        "edge-model-local", "model", "card-local", color="#2563EB",
        points=[(1032, 1015), (1032, 915), (1438, 915), (1438, 842)],
    )
    d.edge(
        "edge-feedback", "card-result", "model", color="#E86A18", dashed=True,
        points=[(1972, 1165), (746, 1165)],
    )

    d.text(
        "title", 240, 18, 1720, 62,
        "基于类事件流与在线学习的输电通道无人机监测系统总体框架",
        size=40, bold=True, align="center",
    )
    d.text(
        "subtitle", 520, 80, 1160, 34,
        "固定场景数据构建 · 设备级模型学习 · 类事件触发 · 原始 RGB 局部识别",
        size=20, color="#64748B", align="center",
    )
    d.vertex("offline-pill", 80, 164, 342, 52, "rounded=1;arcSize=50;fillColor=#2563EB;strokeColor=none;")
    d.text("offline-title", 80, 165, 342, 50, "离线 / 更新阶段", size=27, color="#FFFFFF", bold=True, align="center")
    d.text("offline-note", 445, 174, 410, 32, "设备级场景适配与模型学习", size=18, color="#64748B")
    d.vertex("online-pill", 1050, 164, 308, 52, "rounded=1;arcSize=50;fillColor=#3F7F55;strokeColor=none;")
    d.text("online-title", 1050, 165, 308, 50, "在线监测阶段", size=27, color="#FFFFFF", bold=True, align="center")
    d.text("online-note", 1384, 174, 410, 32, "类事件定位与局部语义检测", size=18, color="#64748B")

    d.card("card-bg", 82, 250, 385, 250, "固定监控设备", "真实背景图像库", background, "#2563EB")
    d.card("card-fg", 565, 250, 385, 250, "无人机前景素材", "真实外观与目标掩膜", foreground, "#E86A18")
    d.vertex("augment-pill", 302, 513, 428, 42, "rounded=1;arcSize=50;fillColor=#FFF7ED;strokeColor=#F2A15F;strokeWidth=2;")
    d.text("augment-text", 312, 516, 408, 35, "尺度 · 姿态 · 亮度 · 位置变换", size=19, color="#9A3412", bold=True, align="center")
    d.card("card-fused", 302, 580, 428, 250, "场景匹配训练数据在线生成", "颜色匹配 + 泊松融合", fused, "#E86A18")
    d.card("card-data", 82, 890, 385, 250, "自动标注训练数据", "目标框同步生成 · 含纯背景负样本", samples, "#2563EB")

    d.vertex(
        "model", 550, 895, 392, 240,
        "shape=hexagon;perimeter=hexagonPerimeter2;fixedSize=1;whiteSpace=wrap;html=1;"
        "fillColor=#F3E8FF;strokeColor=#8455A6;strokeWidth=3;shadow=1;",
    )
    d.text("model-title", 595, 957, 302, 82, "场景自适应<br>无人机检测模型", size=28, color="#3B2458", bold=True, align="center")
    d.text("model-note", 610, 1064, 272, 35, "一机一数据集 · 一机一模型", size=18, color="#6D4B85", align="center")

    d.card("card-rgb", 1052, 250, 326, 250, "连续 RGB 图像", "Iₜ₋₂、Iₜ₋₁、Iₜ", rgb_strip, "#3F7F55")
    d.card("card-diff", 1421, 250, 300, 250, "三帧差分", "提取连续帧变化", frame_diff, "#0891B2")
    d.card("card-event", 1764, 250, 350, 250, "正 / 负类事件流", "红：正事件　蓝：负事件", polarity, "#0891B2")
    d.vertex("event-callout", 1212, 530, 742, 48, "rounded=1;arcSize=50;fillColor=#ECFEFF;strokeColor=#55B4C5;strokeWidth=2;")
    d.text(
        "event-callout-text", 1228, 536, 710, 34,
        "类事件流只回答“在哪里检测”，不直接判定无人机类别",
        size=18, color="#0E7490", bold=True, align="center",
    )
    d.card("card-roi", 1052, 630, 326, 260, "疑似旋翼区域定位", "背景抑制 · 事件配对 · 连通域", event_overlay, "#0891B2")
    d.card("card-local", 1462, 630, 326, 260, "原始 RGB 局部检测", "候选区域内调用场景模型", local_rgb, "#8455A6")
    d.card("card-result", 1830, 630, 284, 260, "监测结果与响应", "定位 · 告警 · 按需回传", detection, "#16A34A")

    for number, x, y, color in (("1", 1399, 375, "#3F7F55"), ("2", 1742, 375, "#0891B2"),
                                ("3", 1420, 760, "#0891B2"), ("4", 1809, 760, "#8455A6")):
        d.vertex(f"step-{number}", x - 18, y - 18, 36, 36, f"ellipse;fillColor={color};strokeColor=none;")
        d.text(f"step-{number}-text", x - 18, y - 18, 36, 36, number, size=18, color="#FFFFFF", bold=True, align="center")

    d.vertex("model-load-pill", 1110, 893, 278, 42, "rounded=1;arcSize=50;fillColor=#EFF6FF;strokeColor=#60A5FA;strokeWidth=2;")
    d.text("model-load-text", 1120, 898, 258, 32, "加载场景自适应模型", size=18, color="#1D4ED8", bold=True, align="center")

    d.vertex("deployment-box", 1082, 950, 1002, 94, "rounded=1;arcSize=10;fillColor=#FFFFFF;strokeColor=#D8E0E8;strokeWidth=2;")
    d.vertex("deployment-image", 1096, 962, 234, 70,
             "shape=image;html=1;imageAspect=0;aspect=fixed;strokeColor=none;" f"image={schematic};")
    d.text("deployment-title", 1354, 960, 600, 34, "固定 RGB 监控终端兼容部署", size=19, bold=True)
    d.text(
        "deployment-note", 1354, 993, 690, 38,
        "变化触发搜索 → 原始 RGB 纹理完成“是否为无人机”的判断",
        size=19, bold=True,
    )
    d.vertex("feedback-pill", 1162, 1092, 502, 54, "rounded=1;arcSize=50;fillColor=#FFF7ED;strokeColor=#F2A15F;strokeWidth=2;")
    d.text(
        "feedback-text", 1174, 1101, 478, 36,
        "高置信样本 / 人工复核 → 在线样本回流与周期增量更新",
        size=17, color="#9A3412", bold=True, align="center",
    )
    d.text(
        "source-note", 1470, 1174, 638, 34,
        "图中照片与实验图均来自当前工程文件夹内的真实素材",
        size=16, color="#64748B", align="right",
    )
    return d


def main() -> None:
    diagram = build()
    diagram.save(OUT_PATH)
    print(OUT_PATH)


if __name__ == "__main__":
    main()
