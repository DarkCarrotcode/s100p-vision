from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .types import Detection


COLORS = {
    "litter": (40, 190, 75),
    "candidate_litter": (230, 190, 35),
    "dynamic": (235, 55, 55),
    "static": (255, 160, 35),
    "unmapped": (128, 128, 128),
    "surface_rejected": (220, 35, 35),
}


def annotate(
    image_path: str,
    output_path: str,
    detections: list[Detection],
    projected: list[dict],
    surface_rejected: list[dict] | None = None,
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    kinds = {(item["label"], tuple(item["bbox_xyxy"])): item["map_kind"] for item in projected}
    for item in surface_rejected or []:
        kinds[(item["label"], tuple(item["bbox_xyxy"]))] = "surface_rejected"
    for detection in detections:
        box = tuple(int(round(v)) for v in detection.bbox_xyxy)
        kind = kinds.get((detection.label, tuple(detection.bbox_xyxy)), "unmapped")
        color = COLORS[kind]
        draw.rectangle(box, outline=color, width=4)
        if detection.polygon:
            draw.line(list(detection.polygon) + [detection.polygon[0]], fill=color, width=3)
        contact = detection.contact_pixels()[1]
        u, v = int(round(contact[0])), int(round(contact[1]))
        draw.ellipse((u - 5, v - 5, u + 5, v + 5), fill=color)
        label = f"{detection.label} {detection.score:.2f} {kind}"
        text_box = draw.textbbox((box[0], box[1]), label, font=font)
        draw.rectangle(text_box, fill=color)
        draw.text((box[0], box[1]), label, fill=(255, 255, 255), font=font)
    image.save(output_path)
