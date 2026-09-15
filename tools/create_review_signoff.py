from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from tools.finalize_vehicle_dataset import (
    REVIEW_SIGNOFF_SCHEMA,
    annotation_review_digest,
    canonical_sha256,
)


def build_signoff_template(capture: dict[str, Any], coco: dict[str, Any]) -> dict[str, Any]:
    frames: dict[str, dict[str, Any]] = {}
    for frame in capture.get("frames", []):
        source = str(frame["image_id"])
        if source in frames:
            raise ValueError(f"duplicate capture image_id: {source}")
        frames[source] = frame
    images_by_numeric_id: dict[int, str] = {}
    for image in coco.get("images", []):
        numeric_id = int(image["id"])
        source = str(image.get("source_image_id", ""))
        if numeric_id in images_by_numeric_id:
            raise ValueError(f"duplicate COCO numeric image id: {numeric_id}")
        images_by_numeric_id[numeric_id] = source
    if set(images_by_numeric_id.values()) != set(frames):
        raise ValueError("reviewed COCO image set does not exactly match the capture manifest")
    annotations_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco.get("annotations", []):
        source = images_by_numeric_id.get(int(annotation["image_id"]))
        if source is None:
            raise ValueError(f"annotation {annotation.get('id')} references an unknown image")
        annotations_by_source[source].append(annotation)
    return {
        "schema": REVIEW_SIGNOFF_SCHEMA,
        "dataset_fingerprint_sha256": capture.get("dataset_fingerprint_sha256"),
        "reviewed_coco_canonical_sha256": canonical_sha256(coco),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "instructions": (
            "After inspecting every final polygon and searching for missed objects, set status=approved, "
            "reviewer and reviewed_utc. For a zero-annotation frame also set empty_confirmed=true. "
            "Never reuse this signoff after editing the reviewed COCO; regenerate and review again."
        ),
        "images": {
            source: {
                "status": "pending",
                "reviewer": "",
                "reviewed_utc": None,
                "annotation_count": len(annotations_by_source[source]),
                "annotations_sha256": annotation_review_digest(annotations_by_source[source]),
                "empty_confirmed": False,
            }
            for source in sorted(frames)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a per-frame review signoff template cryptographically bound to a final COCO file"
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--reviewed-coco", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    capture_path = Path(args.capture_manifest).resolve()
    coco_path = Path(args.reviewed_coco).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite review signoff: {output}")
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    try:
        payload = build_signoff_template(capture, coco)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "schema": payload["schema"],
                "frames_pending_review": len(payload["images"]),
                "empty_candidates_requiring_confirmation": sum(
                    row["annotation_count"] == 0 for row in payload["images"].values()
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
