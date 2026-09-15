from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.vehicle_annotation_contract import (
    blind_test_coco,
    resolve_frame_splits,
    validate_manifest_images,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create and integrity-check a frozen test annotation package without "
            "loading or running any model"
        )
    )
    parser.add_argument("--capture-manifest", required=True)
    parser.add_argument("--group-splits", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest_path = Path(args.capture_manifest).resolve()
    splits_path = Path(args.group_splits).resolve()
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite blind-test annotation package: {output}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "sanitation-target-capture/1":
            raise ValueError(
                f"unsupported capture manifest schema: {manifest.get('schema')}"
            )
        group_splits = json.loads(splits_path.read_text(encoding="utf-8"))
        frame_splits = resolve_frame_splits(manifest, group_splits)
        verified = validate_manifest_images(
            manifest,
            manifest_path.parent,
            frame_splits,
            include_splits={"test"},
        )
        payload = blind_test_coco(manifest, frame_splits)
        if not payload["images"]:
            raise ValueError("at least one frozen test frame is required")
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(
        json.dumps(
            {
                "output": str(output),
                "blind_test_images": len(verified),
                "model_inference_run": False,
                "model_output_embedded": False,
                "ground_truth": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
