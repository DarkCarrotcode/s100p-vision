from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from tools.promote_candidate_litter import promote


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verification(grid: Path) -> dict:
    evidence = "1" * 64
    return {
        "schema": "sanitation-candidate-litter-verification/1",
        "source_grid_sha256": sha256(grid),
        "timestamp_s": 0.6,
        "candidate": {
            "center_xy_m": [3.0, 0.0],
            "radius_m": 0.25,
            "label": "plastic",
        },
        "gates": {
            "traversable_surface": {
                "passed": True, "method": "signed road mask", "evidence_sha256": evidence,
            },
            "within_cleaner_capacity": {
                "passed": True, "method": "metric size gate", "evidence_sha256": evidence,
            },
            "hazard_clear": {
                "passed": True, "method": "human review", "evidence_sha256": evidence,
            },
        },
        "review": {
            "reviewer": "QA operator 07",
            "reviewed_at": "2026-09-07T09:30:00+08:00",
        },
    }


def source_grid(path: Path) -> None:
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=8, height_m=6, resolution_m=0.1,
        origin_x_m=0, origin_y_m=-3, litter_confirmation_hits=2,
    ))
    for timestamp in (0.0, 0.5):
        grid.update_candidate_litter(
            [(3.0, 0.0)], label="candidate_plastic", score=0.9,
            timestamp_s=timestamp,
        )
    grid.save(str(path))


def test_hash_bound_verification_promotes_without_overwriting_source(tmp_path: Path) -> None:
    source = tmp_path / "source.npz"
    source_grid(source)
    before = source.read_bytes()
    verification_path = tmp_path / "verification.json"
    verification_path.write_text(json.dumps(verification(source)), encoding="utf-8")
    output = tmp_path / "promoted.npz"
    receipt_path = tmp_path / "receipt.json"
    receipt = promote(source, verification_path, output, receipt_path)
    assert source.read_bytes() == before
    assert output.is_file() and receipt_path.is_file()
    assert receipt["promoted_cells"] > 0
    promoted = SemanticOccupancyGrid.load(str(output))
    assert float(promoted.litter_score.max()) > 0.0
    assert float(promoted.candidate_litter_score.max()) == 0.0


def test_verification_gate_failure_is_fail_closed(tmp_path: Path) -> None:
    source = tmp_path / "source.npz"
    source_grid(source)
    payload = verification(source)
    payload["gates"]["hazard_clear"]["passed"] = False
    verification_path = tmp_path / "bad.json"
    verification_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hazard_clear"):
        promote(source, verification_path, tmp_path / "out.npz", tmp_path / "receipt.json")


def test_verification_rejects_grid_hash_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source.npz"
    source_grid(source)
    payload = verification(source)
    payload["source_grid_sha256"] = "0" * 64
    verification_path = tmp_path / "wrong_grid.json"
    verification_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="exact source grid"):
        promote(source, verification_path, tmp_path / "out.npz", tmp_path / "receipt.json")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("center", [float("nan"), 0.0]),
        ("radius", float("inf")),
        ("timestamp", float("nan")),
    ],
)
def test_verification_rejects_non_finite_geometry_and_time(
    tmp_path: Path, field: str, value,
) -> None:
    source = tmp_path / "source.npz"
    source_grid(source)
    payload = verification(source)
    if field == "center":
        payload["candidate"]["center_xy_m"] = value
    elif field == "radius":
        payload["candidate"]["radius_m"] = value
    else:
        payload["timestamp_s"] = value
    verification_path = tmp_path / "nonfinite.json"
    verification_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="must be finite"):
        promote(source, verification_path, tmp_path / "out.npz", tmp_path / "receipt.json")
