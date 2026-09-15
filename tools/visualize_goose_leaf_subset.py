from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a contact sheet of GOOSE leaf-mask samples")
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--leaf-id", type=int, default=5)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--tile-width", type=int, default=480)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    pairs = []
    for image_path in sorted((root / "images").rglob("*.png")):
        relative = image_path.relative_to(root / "images")
        mask_path = root / "labels" / relative
        if mask_path.is_file():
            pairs.append((image_path, mask_path))
    pairs = pairs[: args.limit]
    if not pairs:
        raise SystemExit("No matching image/mask pairs found")

    tiles = []
    for image_path, mask_path in pairs:
        image = Image.open(image_path).convert("RGB")
        mask = np.asarray(Image.open(mask_path)) == args.leaf_id
        if mask.shape != (image.height, image.width):
            raise ValueError(f"shape mismatch for {image_path}")
        pixels = np.asarray(image).copy()
        pixels[mask] = (0.45 * pixels[mask] + 0.55 * np.asarray([20, 235, 80])).astype(np.uint8)
        overlay = Image.fromarray(pixels)
        height = round(args.tile_width * image.height / image.width)
        overlay = overlay.resize((args.tile_width, height), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (args.tile_width, height + 30), "white")
        tile.paste(overlay, (0, 30))
        ImageDraw.Draw(tile).text((6, 7), image_path.stem[:68], fill="black")
        tiles.append(tile)

    columns = 2
    rows = (len(tiles) + columns - 1) // columns
    tile_height = max(tile.height for tile in tiles)
    sheet = Image.new("RGB", (columns * args.tile_width, rows * tile_height), (225, 225, 225))
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * args.tile_width, (index // columns) * tile_height))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(output)


if __name__ == "__main__":
    main()
