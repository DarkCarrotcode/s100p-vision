from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig
from tools.promote_candidate_litter import promote


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    output = Path("output/candidate_litter_gate_demo_v2").resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable demo: {output}")
    output.mkdir(parents=True)
    evidence_dir = output / "synthetic_gate_evidence"
    evidence_dir.mkdir()
    evidence_files = {}
    for name, content in {
        "traversable_surface": "synthetic signed road-mask evidence for contract smoke test\n",
        "within_cleaner_capacity": "synthetic metric size evidence for contract smoke test\n",
        "hazard_clear": "synthetic hazard review evidence for contract smoke test\n",
    }.items():
        path = evidence_dir / f"{name}.txt"
        path.write_text(content, encoding="utf-8")
        evidence_files[name] = path

    config = GridConfig(
        width_m=10.0, height_m=6.0, resolution_m=0.1,
        origin_x_m=0.0, origin_y_m=-3.0,
        litter_confirmation_hits=2,
    )
    grid = SemanticOccupancyGrid(config)
    for timestamp in (0.0, 0.5):
        grid.update_candidate_litter(
            [(4.0, 0.0)], label="candidate_plastic", score=0.90,
            timestamp_s=timestamp,
        )
    candidate_grid = output / "candidate_only_grid.npz"
    grid.save(str(candidate_grid))
    grid.render(str(output / "candidate_only_map.png"))

    planner_config = PlannerConfig(
        vehicle_radius_m=0.20,
        safety_margin_m=0.20,
        minimum_litter_observations=2,
        maximum_targets=4,
    )
    before_planner = EnergyAwarePlanner(grid, planner_config)
    before = before_planner.plan(Pose2D(1.0, 0.0, 0.0))
    write_json(output / "plan_before_promotion.json", before.to_dict())
    before_planner.render_plan(before, str(output / "route_before_promotion.png"))

    base_verification = {
        "schema": "sanitation-candidate-litter-verification/1",
        "source_grid_sha256": sha256(candidate_grid),
        "timestamp_s": 0.6,
        "candidate": {
            "center_xy_m": [4.0, 0.0],
            "radius_m": 0.25,
            "label": "plastic",
        },
        "gates": {
            name: {
                "passed": True,
                "method": f"synthetic_{name}_contract_fixture",
                "evidence_sha256": sha256(path),
            }
            for name, path in evidence_files.items()
        },
        "review": {
            "reviewer": "synthetic demo reviewer",
            "reviewed_at": "2026-09-07T10:00:00+08:00",
        },
    }

    failed = json.loads(json.dumps(base_verification))
    failed["gates"]["hazard_clear"]["passed"] = False
    failed_path = output / "verification_hazard_failed.json"
    write_json(failed_path, failed)
    failed_output = output / "must_not_exist_hazard_failed.npz"
    failure_reason = None
    try:
        promote(
            candidate_grid, failed_path, failed_output,
            output / "must_not_exist_hazard_failed_receipt.json",
        )
    except ValueError as error:
        failure_reason = str(error)

    qualified_path = output / "verification_all_gates_passed.json"
    write_json(qualified_path, base_verification)
    promoted_grid_path = output / "promoted_grid.npz"
    receipt_path = output / "promotion_receipt.json"
    receipt = promote(candidate_grid, qualified_path, promoted_grid_path, receipt_path)
    promoted_grid = SemanticOccupancyGrid.load(str(promoted_grid_path))
    promoted_grid.render(str(output / "promoted_map.png"))
    after_planner = EnergyAwarePlanner(promoted_grid, planner_config)
    after = after_planner.plan(Pose2D(1.0, 0.0, 0.0))
    write_json(output / "plan_after_promotion.json", after.to_dict())
    after_planner.render_plan(after, str(output / "route_after_promotion.png"))

    report = {
        "schema": "sanitation-candidate-litter-gate-demo/1",
        "evidence_scope": "synthetic_contract_smoke",
        "candidate_observations": 2,
        "candidate_grid": str(candidate_grid),
        "candidate_grid_sha256": sha256(candidate_grid),
        "before_promotion": {
            "candidate_cells": int((grid.candidate_litter_hits >= 2).sum()),
            "sweepable_litter_cells": int((grid.litter_hits >= 2).sum()),
            "route_legs": len(before.legs),
            "cleaning_targets": len(before.legs),
        },
        "hazard_failure_injection": {
            "rejected": failure_reason is not None,
            "reason": failure_reason,
            "output_grid_created": failed_output.exists(),
        },
        "qualified_promotion": {
            "receipt": str(receipt_path),
            "receipt_sha256": sha256(receipt_path),
            "promoted_cells": receipt["promoted_cells"],
            "remaining_candidate_cells": int((promoted_grid.candidate_litter_hits > 0).sum()),
            "sweepable_litter_cells": int((promoted_grid.litter_hits >= 2).sum()),
            "route_legs": len(after.legs),
            "cleaning_targets": len(after.legs),
        },
        "assertions": {
            "candidate_never_planned": len(before.legs) == 0,
            "failed_hazard_gate_created_no_map": failure_reason is not None and not failed_output.exists(),
            "all_gates_promoted_temporally_confirmed_cells": receipt["promoted_cells"] > 0,
            "promoted_target_is_planned": len(after.legs) > 0,
            "source_grid_remains_candidate_only": float(grid.litter_score.max()) == 0.0,
        },
        "scope_warning": (
            "All evidence bytes are synthetic and prove only the fail-closed software contract. "
            "Target-vehicle road, capacity and hazard gate models/reviews remain required."
        ),
    }
    write_json(output / "report.json", report)
    if not all(report["assertions"].values()):
        raise SystemExit(json.dumps(report["assertions"], indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
