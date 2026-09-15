from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def evenly_spaced_indices(length: int, count: int) -> list[int]:
    if length <= 0 or count <= 0:
        return []
    count = min(length, count)
    if count == 1:
        return [length // 2]
    return [round(index * (length - 1) / (count - 1)) for index in range(count)]


def parse_source(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError(f"Invalid --source {value!r}; expected NAME=IMAGE_DIRECTORY")
    name, raw_path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError("Source name cannot be empty")
    return name, Path(raw_path).resolve()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic, source-balanced PTQ calibration image directory"
    )
    parser.add_argument("--source", action="append", required=True, help="NAME=IMAGE_DIRECTORY; repeat")
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-source", type=int, default=20)
    args = parser.parse_args()
    if args.per_source < 1:
        raise SystemExit("--per-source must be positive")

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen_names: set[str] = set()
    for raw_source in args.source:
        try:
            name, root = parse_source(raw_source)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if name in seen_names:
            raise SystemExit(f"Duplicate source name: {name}")
        seen_names.add(name)
        images = sorted(
            path for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        valid: list[Path] = []
        for path in images:
            try:
                with Image.open(path) as image:
                    image.verify()
                valid.append(path)
            except (OSError, ValueError):
                continue
        selected = [valid[index] for index in evenly_spaced_indices(len(valid), args.per_source)]
        for index, source_path in enumerate(selected):
            relative = source_path.relative_to(root).as_posix()
            short_hash = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:10]
            destination = output / f"{name}_{index:02d}_{short_hash}{source_path.suffix.lower()}"
            shutil.copy2(source_path, destination)
            rows.append({
                "source": name,
                "source_path": str(source_path),
                "destination": str(destination),
                "sha256": file_sha256(destination),
            })

    report = {
        "output": str(output),
        "image_count": len(rows),
        "per_source_requested": args.per_source,
        "sources": sorted(seen_names),
        "selection": "evenly spaced over sorted, successfully decoded training images",
        "warning": (
            "These images are for PTQ calibration only. Quantized accuracy must be evaluated on "
            "held-out validation/test data and then on target-vehicle recordings."
        ),
        "images": rows,
    }
    (output / "calibration_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "images"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
