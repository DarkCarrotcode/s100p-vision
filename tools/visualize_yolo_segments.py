from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


PALETTE = [(40, 190, 75), (40, 150, 240), (245, 170, 35), (205, 70, 210), (230, 80, 80), (40, 210, 205)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual QA for YOLO polygon labels")
    parser.add_argument("--image", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    image = Image.open(args.image).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    width, height = image.size
    for raw in Path(args.label).read_text(encoding="utf-8").splitlines():
        values = raw.split()
        if not values:
            continue
        class_id = int(values[0])
        coords = [float(v) for v in values[1:]]
        color = PALETTE[class_id % len(PALETTE)]
        if len(coords) > 4:
            points = [(coords[i] * width, coords[i + 1] * height) for i in range(0, len(coords), 2)]
            draw.polygon(points, fill=(*color, 75), outline=(*color, 255), width=3)
        else:
            xc, yc, bw, bh = coords
            box = ((xc - bw / 2) * width, (yc - bh / 2) * height, (xc + bw / 2) * width, (yc + bh / 2) * height)
            draw.rectangle(box, outline=(*color, 255), width=3)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
    print(output.resolve())


if __name__ == "__main__":
    main()
