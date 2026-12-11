#!/usr/bin/env python3
"""Create a compact visual comparison of candidate positive/negative event maps."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "output" / "three_frame_diff"
OUTPUT = ROOT / "output" / "system_flowchart" / "event_candidates.png"
FONT = Path("/System/Library/Fonts/STHeiti Medium.ttc")


def main() -> None:
    names = sorted(SOURCE.glob("choice_*_events_rgb.png"))
    tile_w, tile_h, label_h = 304, 190, 34
    sheet = Image.new("RGB", (tile_w * 2, (tile_h + label_h) * 5), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(FONT), 20) if FONT.exists() else ImageFont.load_default()
    for index, path in enumerate(names):
        with Image.open(path) as source:
            image = source.convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        x = (index % 2) * tile_w
        y = (index // 2) * (tile_h + label_h)
        sheet.paste(image, (x, y))
        label = path.name.replace("_events_rgb.png", "")
        draw.text((x + 8, y + tile_h + 5), label, font=font, fill="#172033")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUTPUT, "PNG", optimize=True)
    print(OUTPUT)


if __name__ == "__main__":
    main()
