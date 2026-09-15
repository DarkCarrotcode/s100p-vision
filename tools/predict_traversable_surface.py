from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sanitation_vision.surface_inference import OnnxTraversableSurfaceModel


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate hash-bound development traversable-surface masks"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--verification", required=True)
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("refusing to overwrite a non-empty surface output directory")
    output.mkdir(parents=True, exist_ok=True)
    model = OnnxTraversableSurfaceModel(args.model, args.verification)
    rows = []
    for index, raw_image in enumerate(args.image):
        prediction = model.predict(raw_image)
        mask_path = output / f"{index:06d}_traversable.png"
        probability_path = output / f"{index:06d}_probability.npy"
        Image.fromarray(prediction.mask.astype(np.uint8) * 255, mode="L").save(
            mask_path
        )
        np.save(probability_path, prediction.probability, allow_pickle=False)
        rows.append(
            {
                **prediction.provenance,
                "mask": str(mask_path),
                "mask_sha256": _sha256(mask_path),
                "mask_values": [0, 255],
                "probability": str(probability_path),
                "probability_sha256": _sha256(probability_path),
            }
        )
    report = {
        "schema": "sanitation-traversable-surface-predictions/1",
        "evidence_scope": "public_cross_domain_diagnostic",
        "qualified_for_target_vehicle": False,
        "runtime_contract": model.runtime_contract(),
        "images": rows,
        "limitations": [
            "Public GOOSE training data is not a target sweeper validation set.",
            "ONNX Runtime host measurements are not S100P HBM latency or power measurements.",
            "These masks cannot authorize target-vehicle motion.",
        ],
    }
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "report": str(report_path),
        "report_sha256": _sha256(report_path),
        "images": len(rows),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
