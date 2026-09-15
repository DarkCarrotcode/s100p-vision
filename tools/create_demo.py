from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    output = Path("data/demo")
    output.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (1280, 720), (170, 195, 210))
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 300), (1280, 300), (1280, 720), (0, 720)], fill=(95, 105, 95))
    draw.line([(0, 420), (1280, 420)], fill=(225, 225, 210), width=5)
    # leaf pile
    leaf_polygon = [(300, 586), (350, 548), (430, 555), (475, 606), (420, 635), (330, 630)]
    draw.polygon(leaf_polygon, fill=(155, 92, 35))
    # person/dynamic obstacle
    draw.ellipse((760, 330, 820, 390), fill=(235, 190, 145))
    draw.rectangle((775, 390, 810, 570), fill=(45, 80, 170))
    draw.line((780, 570, 755, 660), fill=(30, 30, 30), width=18)
    draw.line((802, 570, 835, 660), fill=(30, 30, 30), width=18)
    # static cone
    draw.polygon([(1030, 615), (1080, 465), (1130, 615)], fill=(245, 120, 30))
    image.save(output / "frame.png")
    detections = [
        {"label": "leaf", "score": 0.94, "bbox_xyxy": [295, 545, 480, 638], "polygon": leaf_polygon},
        {"label": "person", "score": 0.97, "bbox_xyxy": [748, 325, 845, 665], "dynamic": True, "track_id": 7},
        {"label": "cone", "score": 0.91, "bbox_xyxy": [1025, 460, 1135, 620]}
    ]
    with open(output / "detections.json", "w", encoding="utf-8") as stream:
        json.dump(detections, stream, indent=2)
    print(output.resolve())


if __name__ == "__main__":
    main()

