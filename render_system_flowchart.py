#!/usr/bin/env python3
"""Render the Chinese system framework diagram from real project imagery."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "system_flowchart"
SVG_PATH = OUT_DIR / "system_flowchart.svg"


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def fit(image: Image.Image, size: tuple[int, int], centering=(0.5, 0.5)) -> Image.Image:
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS, centering=centering)


def data_uri(image: Image.Image, quality: int = 82) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=True, progressive=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def crop_poisson_panel(index: int) -> Image.Image:
    source = load_rgb(ROOT / "overleaf_small_target_revision" / "possion.png")
    bounds = ((0, 0, 333, 330), (350, 0, 690, 330), (708, 0, 1041, 330),
              (1057, 0, 1396, 330), (1412, 0, 1748, 330))
    return source.crop(bounds[index])


def event_asset(name: str) -> Image.Image:
    return load_rgb(ROOT / "output" / "three_frame_diff" / name)


def make_rgb_strip() -> Image.Image:
    video_path = ROOT / "input" / "recording_20260513_dianwangshipai.avi"
    capture = cv2.VideoCapture(str(video_path))
    frames: list[Image.Image] = []
    for frame_index in (2, 3, 4):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Unable to read video frame {frame_index}")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(frame).crop((0, 1100, 760, 1860))
        frames.append(fit(image, (210, 178), centering=(0.45, 0.5)))
    capture.release()

    strip = Image.new("RGB", (646, 178), "white")
    draw = ImageDraw.Draw(strip)
    for i, image in enumerate(frames):
        x = i * 218
        strip.paste(image, (x, 0))
        draw.rectangle((x, 0, x + 209, 177), outline=(235, 238, 242), width=3)
    return strip


def make_frame_crop(frame_index: int = 4) -> Image.Image:
    video_path = ROOT / "input" / "recording_20260513_dianwangshipai.avi"
    capture = cv2.VideoCapture(str(video_path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Unable to read video frame {frame_index}")
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame).crop((0, 1100, 760, 1860))


def make_detection_crop() -> Image.Image:
    image = make_frame_crop(4)
    draw = ImageDraw.Draw(image)
    # Frame 4 reviewed ground truth: x=[0, 289], y=[1428, 1563].
    box = (2, 328, 289, 463)
    draw.rectangle(box, outline=(23, 192, 107), width=10)
    font_path = Path("/System/Library/Fonts/PingFang.ttc")
    font = ImageFont.truetype(str(font_path), 34) if font_path.exists() else ImageFont.load_default()
    label = "无人机  0.86"
    text_box = draw.textbbox((0, 0), label, font=font)
    label_w = text_box[2] - text_box[0] + 24
    label_h = text_box[3] - text_box[1] + 18
    draw.rectangle((2, 328 - label_h, 2 + label_w, 328), fill=(23, 192, 107))
    draw.text((14, 328 - label_h + 4), label, fill="white", font=font)
    return image


def image_card(
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    subtitle: str,
    image_uri: str,
    accent: str,
    clip_id: str,
) -> str:
    image_y = y + 56
    image_h = h - 102
    return f"""
    <g>
      <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="18" class="card"/>
      <rect x="{x}" y="{y}" width="8" height="{h}" rx="4" fill="{accent}"/>
      <text x="{x + 24}" y="{y + 36}" class="card-title">{title}</text>
      <clipPath id="{clip_id}"><rect x="{x + 18}" y="{image_y}" width="{w - 36}" height="{image_h}" rx="10"/></clipPath>
      <image href="{image_uri}" x="{x + 18}" y="{image_y}" width="{w - 36}" height="{image_h}"
             preserveAspectRatio="xMidYMid slice" clip-path="url(#{clip_id})"/>
      <rect x="{x + 18}" y="{image_y}" width="{w - 36}" height="{image_h}" rx="10" class="image-frame"/>
      <text x="{x + 24}" y="{y + h - 18}" class="card-subtitle">{subtitle}</text>
    </g>"""


def multiline_text(x: int, y: int, lines: list[str], cls: str, gap: int = 34) -> str:
    tspans = "".join(
        f'<tspan x="{x}" dy="{0 if i == 0 else gap}">{line}</tspan>'
        for i, line in enumerate(lines)
    )
    return f'<text x="{x}" y="{y}" class="{cls}" text-anchor="middle">{tspans}</text>'


def build_svg() -> str:
    background = data_uri(fit(load_rgb(ROOT / "overleaf_small_target_revision" / "pure_background.png"), (720, 400), (0.56, 0.54)))
    foreground = data_uri(fit(crop_poisson_panel(0), (520, 360), (0.5, 0.43)))
    fused = data_uri(fit(crop_poisson_panel(4), (720, 400), (0.5, 0.52)))
    samples = data_uri(fit(load_rgb(ROOT / "overleaf_small_target_revision" / "possion_result.jpg"), (760, 420)))
    schematic = data_uri(
        fit(load_rgb(ROOT.parent / "poisson_image_editing" / "event_rgb_geometry_edited_v2.png"),
            (680, 360), (0.54, 0.5)),
        80,
    )
    rgb_strip = data_uri(make_rgb_strip(), 84)
    local_rgb = data_uri(fit(make_frame_crop(4), (560, 360), (0.44, 0.5)), 86)
    frame_diff = data_uri(fit(event_asset("choice_04_frame_0004_three_frame_diff_mask.png"), (560, 360)), 86)
    polarity = data_uri(fit(event_asset("choice_04_frame_0004_events_black.png"), (560, 360)), 88)
    event_overlay = data_uri(fit(event_asset("choice_04_frame_0004_events_rgb.png"), (560, 360), (0.45, 0.5)), 86)
    detection = data_uri(fit(make_detection_crop(), (560, 360), (0.44, 0.5)), 86)

    parts = [f"""<svg xmlns="http://www.w3.org/2000/svg" width="2200" height="1300" viewBox="0 0 2200 1300">
  <defs>
    <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
      <feDropShadow dx="0" dy="5" stdDeviation="8" flood-color="#0f172a" flood-opacity="0.10"/>
    </filter>
    <marker id="arrow" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="10" markerHeight="10" orient="auto-start-reverse">
      <path d="M 0 0 L 12 6 L 0 12 z" fill="#334155"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="10" markerHeight="10" orient="auto-start-reverse">
      <path d="M 0 0 L 12 6 L 0 12 z" fill="#2563eb"/>
    </marker>
    <marker id="arrow-orange" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="10" markerHeight="10" orient="auto-start-reverse">
      <path d="M 0 0 L 12 6 L 0 12 z" fill="#e86a18"/>
    </marker>
    <style>
      text {{ font-family: "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; fill: #172033; }}
      .title {{ font-size: 48px; font-weight: 700; letter-spacing: 1px; }}
      .subtitle {{ font-size: 21px; fill: #64748b; }}
      .zone-title {{ font-size: 30px; font-weight: 700; fill: #ffffff; }}
      .zone-note {{ font-size: 18px; fill: #64748b; }}
      .card {{ fill: #ffffff; stroke: #d6dee8; stroke-width: 2; filter: url(#shadow); }}
      .card-title {{ font-size: 23px; font-weight: 700; }}
      .card-subtitle {{ font-size: 17px; fill: #526175; }}
      .image-frame {{ fill: none; stroke: #d9e2ec; stroke-width: 2; }}
      .flow {{ fill: none; stroke: #334155; stroke-width: 4; marker-end: url(#arrow); }}
      .flow-blue {{ fill: none; stroke: #2563eb; stroke-width: 4; marker-end: url(#arrow-blue); }}
      .feedback {{ fill: none; stroke: #e86a18; stroke-width: 4; stroke-dasharray: 12 10; marker-end: url(#arrow-orange); }}
      .model-title {{ font-size: 29px; font-weight: 700; fill: #3b2458; }}
      .model-subtitle {{ font-size: 19px; fill: #6d4b85; }}
      .step {{ font-size: 18px; font-weight: 700; fill: white; text-anchor: middle; dominant-baseline: middle; }}
      .callout {{ font-size: 19px; font-weight: 600; }}
      .legend {{ font-size: 17px; fill: #526175; }}
    </style>
  </defs>

  <rect width="2200" height="1300" fill="#f8fafc"/>
  <text x="1100" y="66" class="title" text-anchor="middle">基于类事件流与在线学习的输电通道无人机监测系统总体框架</text>
  <text x="1100" y="108" class="subtitle" text-anchor="middle">固定场景数据构建 · 设备级模型学习 · 类事件触发 · 原始 RGB 局部识别</text>

  <rect x="44" y="142" width="946" height="1078" rx="28" fill="#eff6ff" stroke="#2563eb" stroke-width="3" stroke-dasharray="14 12"/>
  <rect x="1015" y="142" width="1141" height="1078" rx="28" fill="#f0fdf4" stroke="#3f7f55" stroke-width="3" stroke-dasharray="14 12"/>
  <rect x="80" y="164" width="342" height="52" rx="26" fill="#2563eb"/>
  <text x="251" y="199" class="zone-title" text-anchor="middle" fill="white">离线 / 更新阶段</text>
  <text x="445" y="196" class="zone-note">设备级场景适配与模型学习</text>
  <rect x="1050" y="164" width="308" height="52" rx="26" fill="#3f7f55"/>
  <text x="1204" y="199" class="zone-title" text-anchor="middle" fill="white">在线监测阶段</text>
  <text x="1384" y="196" class="zone-note">类事件定位与局部语义检测</text>
"""]

    parts.append(image_card(82, 250, 385, 250, "固定监控设备", "真实背景图像库", background, "#2563eb", "clip-bg"))
    parts.append(image_card(565, 250, 385, 250, "无人机前景素材", "真实外观与目标掩膜", foreground, "#e86a18", "clip-fg"))
    parts.append(f"""
      <path d="M 275 500 V 542 H 472" class="flow"/>
      <path d="M 757 500 V 542 H 560" class="flow"/>
      <rect x="302" y="513" width="428" height="42" rx="21" fill="#fff7ed" stroke="#f2a15f" stroke-width="2"/>
      <text x="516" y="541" class="callout" text-anchor="middle" fill="#9a3412">尺度 · 姿态 · 亮度 · 位置变换</text>
      <path d="M 516 555 V 580" class="flow"/>
    """)
    parts.append(image_card(302, 580, 428, 250, "场景匹配训练数据在线生成", "颜色匹配 + 泊松融合", fused, "#e86a18", "clip-fused"))
    parts.append("""
      <path d="M 516 830 V 862 H 274 V 890" class="flow"/>
    """)
    parts.append(image_card(82, 890, 385, 250, "自动标注训练数据", "目标框同步生成 · 含纯背景负样本", samples, "#2563eb", "clip-samples"))
    parts.append("""
      <path d="M 467 1015 H 555" class="flow-blue"/>
      <path d="M 610 895 L 882 895 L 942 1015 L 882 1135 L 610 1135 L 550 1015 Z"
            fill="#f3e8ff" stroke="#8455a6" stroke-width="3" filter="url(#shadow)"/>
    """)
    parts.append(multiline_text(746, 986, ["场景自适应", "无人机检测模型"], "model-title", 39))
    parts.append('<text x="746" y="1084" class="model-subtitle" text-anchor="middle">一机一数据集 · 一机一模型</text>')

    parts.append(image_card(1052, 250, 326, 250, "连续 RGB 图像", "Iₜ₋₂、Iₜ₋₁、Iₜ", rgb_strip, "#3f7f55", "clip-rgb"))
    parts.append(image_card(1421, 250, 300, 250, "三帧差分", "提取连续帧变化", frame_diff, "#0891b2", "clip-diff"))
    parts.append(image_card(1764, 250, 350, 250, "正 / 负类事件流", "红：正事件　蓝：负事件", polarity, "#0891b2", "clip-event"))
    parts.append("""
      <path d="M 1378 375 H 1421" class="flow"/>
      <path d="M 1721 375 H 1764" class="flow"/>
      <circle cx="1399" cy="375" r="18" fill="#3f7f55"/><text x="1399" y="376" class="step">1</text>
      <circle cx="1742" cy="375" r="18" fill="#0891b2"/><text x="1742" y="376" class="step">2</text>
      <rect x="1212" y="530" width="742" height="48" rx="24" fill="#ecfeff" stroke="#55b4c5" stroke-width="2"/>
      <text x="1583" y="562" class="callout" text-anchor="middle" fill="#0e7490">类事件流只回答“在哪里检测”，不直接判定无人机类别</text>
      <path d="M 1939 500 V 604 H 1215 V 630" class="flow"/>
    """)
    parts.append(image_card(1052, 630, 326, 260, "疑似旋翼区域定位", "背景抑制 · 事件配对 · 连通域", event_overlay, "#0891b2", "clip-roi"))
    parts.append(image_card(1462, 630, 326, 260, "原始 RGB 局部检测", "候选区域内调用场景模型", local_rgb, "#8455a6", "clip-local"))
    parts.append(image_card(1830, 630, 284, 260, "监测结果与响应", "定位 · 告警 · 按需回传", detection, "#16a34a", "clip-result"))
    parts.append(f"""
      <path d="M 1378 760 H 1462" class="flow"/>
      <path d="M 1788 760 H 1830" class="flow"/>
      <circle cx="1420" cy="760" r="18" fill="#0891b2"/><text x="1420" y="761" class="step">3</text>
      <circle cx="1809" cy="760" r="18" fill="#8455a6"/><text x="1809" y="761" class="step">4</text>
      <path d="M 942 1015 H 1032 V 915 H 1438 V 842 H 1462" class="flow-blue"/>
      <rect x="1110" y="893" width="278" height="42" rx="21" fill="#eff6ff" stroke="#60a5fa" stroke-width="2"/>
      <text x="1249" y="921" class="callout" text-anchor="middle" fill="#1d4ed8">加载场景自适应模型</text>

      <rect x="1082" y="950" width="1002" height="94" rx="18" fill="#ffffff" stroke="#d8e0e8" stroke-width="2"/>
      <clipPath id="clip-schematic"><rect x="1096" y="962" width="234" height="70" rx="10"/></clipPath>
      <image href="{schematic}" x="1096" y="962" width="234" height="70" preserveAspectRatio="xMidYMid slice" clip-path="url(#clip-schematic)"/>
      <text x="1354" y="985" class="callout">固定 RGB 监控终端兼容部署</text>
      <text x="1354" y="1018" class="callout">变化触发搜索　→　原始 RGB 纹理完成“是否为无人机”的判断</text>

      <path d="M 1972 890 V 1165 H 746 V 1135" class="feedback"/>
      <rect x="1162" y="1092" width="502" height="54" rx="27" fill="#fff7ed" stroke="#f2a15f" stroke-width="2"/>
      <text x="1413" y="1127" class="callout" text-anchor="middle" fill="#9a3412">高置信样本 / 人工复核 → 在线样本回流与周期增量更新</text>

      <text x="2108" y="1201" class="legend" text-anchor="end">图中照片与实验图均来自当前工程文件夹内的真实素材</text>
  </svg>""")
    return "".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(build_svg(), encoding="utf-8")
    print(SVG_PATH)


if __name__ == "__main__":
    main()
