from __future__ import annotations

import argparse
import json
from pathlib import Path

from sanitation_vision.cleaning_outcome import (
    CLEANING_OUTCOME_LIMITS,
    CLEANING_OUTCOME_SCHEMA,
    analyze_cleaning_outcome,
)
from sanitation_vision.deployment_evidence import canonical_sha256, sha256_file


def _reference(path: Path) -> dict[str, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an immutable before/after cleaning outcome from audited COCO polygons"
    )
    parser.add_argument("--before-image", required=True)
    parser.add_argument("--before-coco", required=True)
    parser.add_argument("--after-image", required=True)
    parser.add_argument("--after-coco", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--minimum-discrete-litter-instances", type=int, default=10)
    parser.add_argument("--minimum-leaf-pixels", type=int, default=10000)
    parser.add_argument("--minimum-recovery", type=float, default=0.95)
    args = parser.parse_args()
    if (
        args.minimum_discrete_litter_instances
        < CLEANING_OUTCOME_LIMITS["minimum_discrete_litter_instances"]
        or args.minimum_leaf_pixels < CLEANING_OUTCOME_LIMITS["minimum_leaf_pixels"]
        or args.minimum_recovery < CLEANING_OUTCOME_LIMITS["minimum_recovery"]
    ):
        raise ValueError("cleaning outcome gates may not weaken production limits")
    paths = {
        "before_image": Path(args.before_image).resolve(),
        "before_coco": Path(args.before_coco).resolve(),
        "after_image": Path(args.after_image).resolve(),
        "after_coco": Path(args.after_coco).resolve(),
        "metadata": Path(args.metadata).resolve(),
    }
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f"refusing to overwrite existing cleaning outcome: {output}")
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    analysis = analyze_cleaning_outcome(
        paths["before_image"],
        paths["before_coco"],
        paths["after_image"],
        paths["after_coco"],
        metadata,
        minimum_discrete_litter_instances=args.minimum_discrete_litter_instances,
        minimum_leaf_pixels=args.minimum_leaf_pixels,
        minimum_recovery=args.minimum_recovery,
    )
    report = {
        "schema": CLEANING_OUTCOME_SCHEMA,
        "evidence_scope": "target_vehicle",
        **analysis,
        "inputs": {name: _reference(path) for name, path in paths.items()},
        "scope": (
            "Independent fixed-camera before/after physical cleaning evidence. "
            "Coverage is the worst supported recovery across discrete litter count "
            "and union leaf-mask pixels; every material stratum must also pass."
        ),
    }
    report["receipt_id"] = canonical_sha256(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["qualified"] else 2)


if __name__ == "__main__":
    main()
