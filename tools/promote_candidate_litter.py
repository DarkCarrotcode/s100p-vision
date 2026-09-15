from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.mapping import SemanticOccupancyGrid


SCHEMA = "sanitation-candidate-litter-verification/1"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
GATES = ("traversable_surface", "within_cleaner_capacity", "hazard_clear")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_verification(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"verification schema must be {SCHEMA}")
    source_hash = payload.get("source_grid_sha256")
    if not isinstance(source_hash, str) or SHA256.fullmatch(source_hash) is None:
        raise ValueError("source_grid_sha256 must be 64 lowercase hexadecimal characters")
    candidate = payload.get("candidate")
    if not isinstance(candidate, dict):
        raise ValueError("verification candidate must be an object")
    center = candidate.get("center_xy_m")
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError("candidate.center_xy_m must contain x and y")
    try:
        center_xy_m = [float(center[0]), float(center[1])]
        radius_m = float(candidate.get("radius_m"))
        timestamp_s = float(payload.get("timestamp_s"))
    except (TypeError, ValueError) as error:
        raise ValueError("candidate center/radius/timestamp must be numeric") from error
    if not all(math.isfinite(value) for value in (*center_xy_m, radius_m, timestamp_s)):
        raise ValueError("candidate center/radius/timestamp must be finite")
    if radius_m <= 0.0 or timestamp_s < 0.0:
        raise ValueError("candidate radius must be positive and timestamp nonnegative")
    label = candidate.get("label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("candidate.label must be non-empty")
    gates = payload.get("gates")
    if not isinstance(gates, dict) or set(gates) != set(GATES):
        raise ValueError(f"verification gates must be exactly {sorted(GATES)}")
    for name in GATES:
        gate = gates[name]
        if not isinstance(gate, dict) or gate.get("passed") is not True:
            raise ValueError(f"verification gate did not pass: {name}")
        method = gate.get("method")
        digest = gate.get("evidence_sha256")
        if not isinstance(method, str) or not method.strip():
            raise ValueError(f"verification gate {name} requires a non-empty method")
        if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
            raise ValueError(f"verification gate {name} requires evidence_sha256")
    review = payload.get("review")
    if not isinstance(review, dict):
        raise ValueError("verification review must be an object")
    reviewer = review.get("reviewer")
    if not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("verification requires a named reviewer")
    try:
        reviewed_at = datetime.fromisoformat(str(review.get("reviewed_at")))
    except ValueError as error:
        raise ValueError("reviewed_at must be ISO-8601") from error
    if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
        raise ValueError("reviewed_at must include an explicit timezone")
    return {
        "source_grid_sha256": source_hash,
        "center_xy_m": center_xy_m,
        "radius_m": radius_m,
        "label": label.strip(),
        "timestamp_s": timestamp_s,
        "gates": gates,
        "reviewer": reviewer.strip(),
        "reviewed_at": reviewed_at.isoformat(),
    }


def promote(
    grid_path: Path,
    verification_path: Path,
    output_grid_path: Path,
    receipt_path: Path,
) -> dict[str, Any]:
    grid_path = grid_path.resolve()
    verification_path = verification_path.resolve()
    output_grid_path = output_grid_path.resolve()
    receipt_path = receipt_path.resolve()
    if not grid_path.is_file() or not verification_path.is_file():
        raise FileNotFoundError("source grid and verification JSON must exist")
    if output_grid_path.exists() or receipt_path.exists():
        raise FileExistsError("candidate promotion refuses to overwrite output artifacts")
    payload = json.loads(verification_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("verification JSON must contain an object")
    verified = validate_verification(payload)
    actual_source_hash = file_sha256(grid_path)
    if verified["source_grid_sha256"] != actual_source_hash:
        raise ValueError("verification is not bound to this exact source grid")
    grid = SemanticOccupancyGrid.load(str(grid_path))
    promoted = grid.promote_candidate_litter(
        tuple(verified["center_xy_m"]),
        verified["radius_m"],
        label=verified["label"],
        timestamp_s=verified["timestamp_s"],
        traversable_surface=verified["gates"]["traversable_surface"]["passed"],
        within_cleaner_capacity=verified["gates"]["within_cleaner_capacity"]["passed"],
        hazard_clear=verified["gates"]["hazard_clear"]["passed"],
        verification_source=(
            f"{verified['reviewer']}@{verified['reviewed_at']};"
            + ";".join(
                f"{name}:{verified['gates'][name]['method']}:"
                f"{verified['gates'][name]['evidence_sha256']}"
                for name in GATES
            )
        ),
    )
    if promoted <= 0:
        raise ValueError(
            "no temporally confirmed candidate cells fall inside the verified region"
        )
    output_grid_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(output_grid_path))
    receipt = {
        "schema": "sanitation-candidate-litter-promotion-receipt/1",
        "source_grid": str(grid_path),
        "source_grid_sha256": actual_source_hash,
        "verification": str(verification_path),
        "verification_sha256": file_sha256(verification_path),
        "output_grid": str(output_grid_path),
        "output_grid_sha256": file_sha256(output_grid_path),
        "promoted_cells": promoted,
        "candidate": {
            "center_xy_m": verified["center_xy_m"],
            "radius_m": verified["radius_m"],
            "label": verified["label"],
        },
        "review": {
            "reviewer": verified["reviewer"],
            "reviewed_at": verified["reviewed_at"],
        },
        "gate_evidence": verified["gates"],
        "safety_semantics": (
            "Only cells supported by temporally confirmed candidate evidence were promoted. "
            "The source map was not overwritten."
        ),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Promote confirmed candidate litter using hash-bound semantic gate evidence"
    )
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--verification", required=True, type=Path)
    parser.add_argument("--output-grid", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    receipt = promote(args.grid, args.verification, args.output_grid, args.receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
