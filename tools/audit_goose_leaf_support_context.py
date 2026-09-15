from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


LEAF_ID = 5
HARDSCAPE_IDS = frozenset({3, 7, 9, 11, 21, 23})
GENERIC_TRAVERSABLE_IDS = frozenset({3, 7, 9, 11, 21, 23, 24, 31})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    ring_radius_px: int = 24,
) -> dict[str, Any]:
    if ring_radius_px < 1 or ring_radius_px > 256:
        raise ValueError("ring radius must be in [1, 256]")
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("manifest records must be non-empty")
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * ring_radius_px + 1, 2 * ring_radius_px + 1)
    )
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        sequence = str(record["sequence"])
        stem = str(record["stem"])
        mask_path = manifest_path.parent / "labels" / sequence / f"{stem}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        with Image.open(mask_path) as handle:
            labels = np.asarray(handle)
        if labels.ndim != 2:
            raise ValueError(f"label-id mask must be grayscale: {mask_path}")
        leaf = labels == LEAF_ID
        dilated = cv2.dilate(leaf.astype(np.uint8), kernel, iterations=1) > 0
        ring = dilated & ~leaf
        ring_values = labels[ring]
        ring_pixels = int(ring_values.size)
        histogram = {
            str(int(label_id)): int(count)
            for label_id, count in zip(*np.unique(ring_values, return_counts=True))
        }
        hardscape_pixels = int(np.count_nonzero(np.isin(ring_values, tuple(HARDSCAPE_IDS))))
        generic_pixels = int(
            np.count_nonzero(np.isin(ring_values, tuple(GENERIC_TRAVERSABLE_IDS)))
        )
        rows.append({
            "index": index,
            "sequence": sequence,
            "stem": stem,
            "kind": str(record["kind"]),
            "leaf_pixels": int(np.count_nonzero(leaf)),
            "ring_pixels": ring_pixels,
            "hardscape_context_fraction": hardscape_pixels / ring_pixels if ring_pixels else 0.0,
            "generic_traversable_context_fraction": generic_pixels / ring_pixels if ring_pixels else 0.0,
            "ring_label_id_histogram": histogram,
            "mask_path": str(mask_path),
            "mask_sha256": _sha256(mask_path),
        })
    positive = [row for row in rows if row["kind"] == "positive"]
    result = {
        "schema": "goose-leaf-support-context-audit/1.0",
        "manifest": {
            "path": str(manifest_path),
            "sha256": _sha256(manifest_path),
        },
        "policy": {
            "leaf_label_id": LEAF_ID,
            "ring_radius_px": ring_radius_px,
            "hardscape_label_ids": sorted(HARDSCAPE_IDS),
            "generic_traversable_label_ids": sorted(GENERIC_TRAVERSABLE_IDS),
        },
        "aggregate": {
            "frames": len(rows),
            "positive_frames": len(positive),
            "positive_hardscape_context_at_least_0_50": sum(
                row["hardscape_context_fraction"] >= 0.50 for row in positive
            ),
            "positive_hardscape_context_at_least_0_80": sum(
                row["hardscape_context_fraction"] >= 0.80 for row in positive
            ),
            "positive_generic_context_at_least_0_50": sum(
                row["generic_traversable_context_fraction"] >= 0.50 for row in positive
            ),
            "positive_generic_context_at_least_0_80": sum(
                row["generic_traversable_context_fraction"] >= 0.80 for row in positive
            ),
        },
        "rows": rows,
        "qualification": {
            "source_domain_composition_audit": True,
            "target_vehicle_validation": False,
            "motion_authorized": False,
        },
    }
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit GOOSE label IDs surrounding fallen-leaf pixels"
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ring-radius-px", type=int, default=24)
    args = parser.parse_args()
    result = audit_manifest(args.manifest, args.output, ring_radius_px=args.ring_radius_px)
    print(json.dumps({
        "schema": result["schema"],
        "aggregate": result["aggregate"],
        "output": str(Path(args.output).resolve()),
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
