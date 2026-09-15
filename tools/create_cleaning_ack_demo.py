from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.cli import build_parser, commit_cleaning
from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import ACK_FRAME_SIZE, McuExecutionTracker, encode_ack, export_plan, validate_ack_log
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rejected(action: Callable[[], object]) -> str | None:
    try:
        action()
    except (RuntimeError, ValueError) as error:
        return str(error)
    return None


def _commit_args(*, grid: Path, plan: Path, ack: Path, output: Path):
    return build_parser().parse_args(
        [
            "clean-commit",
            "--grid",
            str(grid),
            "--plan",
            str(plan),
            "--ack-log",
            str(ack),
            "--evidence-scope",
            "target_vehicle",
            "--output",
            str(output),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create synthetic cleaning ACK transaction and fault evidence"
    )
    parser.add_argument("--output", default="output/cleaning_ack_demo_v1")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f"refusing to overwrite existing demo directory: {output}")
    output.mkdir(parents=True)

    grid = SemanticOccupancyGrid(
        GridConfig(
            width_m=6.0,
            height_m=4.0,
            resolution_m=0.1,
            origin_x_m=0.0,
            origin_y_m=-2.0,
            litter_confirmation_hits=2,
        )
    )
    # Keep the fixture plan identity reproducible while production maps
    # continue to receive a random 128-bit lineage when they are created.
    grid.lineage_id = "0123456789abcdeffedcba9876543210"
    for timestamp_s in (0.0, 0.1):
        grid.update_litter(
            [(3.0, 0.0)], label="litter", score=0.8, timestamp_s=timestamp_s
        )
    planner_config = PlannerConfig(
        vehicle_radius_m=0.0,
        safety_margin_m=0.0,
        minimum_litter_observations=2,
        cleaning_radius_m=0.5,
    )
    plan = EnergyAwarePlanner(grid, planner_config).plan(Pose2D(0.5, 0.0, 0.0))
    if not plan.legs:
        raise RuntimeError("demo setup failed to produce a cleaning target")
    plan_payload = plan.to_dict()
    plan_path = output / "plan.json"
    plan_path.write_text(
        json.dumps(plan_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    export_plan(plan_payload, output / "mcu_plan.bin")

    # This arrives after the immutable plan snapshot. It is intentionally
    # inside the cleaner radius and therefore tests revision-aware clearing.
    residual_xy = (3.35, 0.0)
    grid.update_litter(
        [residual_xy], label="litter", score=0.9, timestamp_s=0.2
    )
    before_path = output / "grid_before_commit.npz"
    grid.save(str(before_path))

    checkpoint = next(
        command
        for command in plan_payload["commands"]
        if command["action"] == "target_reached"
        and command.get("commit_eligible") is True
    )
    ack_frames: list[bytes] = []
    for command in plan_payload["commands"]:
        if command["action"] == "target_reached":
            continue
        ack_frames.append(
            encode_ack(
                plan.plan_id,
                int(command["id"]),
                str(command["action"]),
                cleaning=bool(command.get("cleaning", False)),
            )
        )
        if int(command["id"]) == int(checkpoint["ack_after_command_id"]):
            break
    ack_payload = b"".join(ack_frames)
    ack_path = output / "completed_acks.bin"
    ack_path.write_bytes(ack_payload)

    after_path = output / "grid_after_commit.npz"
    with redirect_stdout(io.StringIO()):
        commit_cleaning(
            _commit_args(
                grid=before_path,
                plan=plan_path,
                ack=ack_path,
                output=after_path,
            )
        )
    receipt_path = after_path.with_suffix(".npz.commit.json")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    after = SemanticOccupancyGrid.load(str(after_path))
    old_cell = after.world_to_cell(3.0, 0.0)
    residual_cell = after.world_to_cell(*residual_xy)
    if old_cell is None or residual_cell is None:
        raise RuntimeError("demo coordinates unexpectedly fall outside the map")

    # One more real observation confirms that the preserved residual is
    # available to the next planner rather than silently lost.
    after.update_litter(
        [residual_xy], label="litter", score=0.9, timestamp_s=0.3
    )
    reobserved_path = output / "grid_after_reobservation.npz"
    after.save(str(reobserved_path))
    replacement = EnergyAwarePlanner(after, planner_config).plan(
        Pose2D(3.0, 0.0, 0.0)
    )
    replacement_path = output / "replacement_plan.json"
    replacement_path.write_text(
        json.dumps(replacement.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    foreign = (
        encode_ack(
            "1111111111111111",
            int(next(c for c in plan_payload["commands"] if c["action"] != "target_reached")["id"]),
            str(next(c for c in plan_payload["commands"] if c["action"] != "target_reached")["action"]),
        )
        + ack_payload[ACK_FRAME_SIZE:]
    )
    corrupted = bytearray(ack_payload)
    corrupted[-1] ^= 0x01
    tampered = deepcopy(plan_payload)
    tampered["legs"][0]["target"]["x_m"] += 0.75

    replay_reason = _rejected(
        lambda: commit_cleaning(
            _commit_args(
                grid=after_path,
                plan=plan_path,
                ack=ack_path,
                output=output / "forbidden_replay_output.npz",
            )
        )
    )
    out_of_order_reason = _rejected(
        lambda: validate_ack_log(plan_payload, ack_payload[ACK_FRAME_SIZE:])
    )
    foreign_reason = _rejected(lambda: validate_ack_log(plan_payload, foreign))
    crc_reason = _rejected(lambda: validate_ack_log(plan_payload, bytes(corrupted)))
    tamper_reason = _rejected(lambda: McuExecutionTracker(tampered))

    checks = {
        "old_plan_evidence_cleared": float(after.litter_score[old_cell]) == 0.0,
        "post_plan_residual_preserved": float(after.litter_score[residual_cell]) > 0.0,
        "residual_reenters_next_plan": len(replacement.legs) >= 1,
        "ack_replay_rejected": replay_reason is not None and "already committed" in replay_reason,
        "out_of_order_ack_rejected": out_of_order_reason is not None,
        "foreign_plan_ack_rejected": foreign_reason is not None and "another plan" in foreign_reason,
        "corrupt_crc_rejected": crc_reason is not None and "CRC32" in crc_reason,
        "tampered_plan_rejected": tamper_reason is not None and "plan_id" in tamper_reason,
        "receipt_binds_all_inputs": all(
            (
                receipt.get("plan_sha256"),
                receipt.get("input_grid_sha256"),
                receipt.get("ack_log", {}).get("sha256"),
                receipt.get("output_sha256"),
            )
        ),
    }
    report = {
        "schema": "sanitation-cleaning-ack-demo/1",
        "evidence_scope": "synthetic",
        "passed": all(checks.values()),
        "checks": checks,
        "plan": {
            "plan_id": plan.plan_id,
            "identity_schema": plan.plan_identity_schema,
            "source_map_lineage_id": plan.source_map_lineage_id,
            "source_map_revision": plan.source_map_revision,
            "checkpoint_target_id": checkpoint["target_id"],
            "checkpoint_ack_after_command_id": checkpoint["ack_after_command_id"],
        },
        "transaction": {
            "ack_frames": len(ack_frames),
            "ack_bytes": len(ack_payload),
            "input_grid_revision": receipt["input_grid_revision"],
            "output_grid_revision": receipt["output_grid_revision"],
            "cleared": receipt["committed"],
            "replacement_targets": len(replacement.legs),
        },
        "fault_injection": {
            "replay": replay_reason,
            "out_of_order": out_of_order_reason,
            "foreign_plan": foreign_reason,
            "corrupt_crc": crc_reason,
            "tampered_plan": tamper_reason,
        },
        "artifacts": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in (
                plan_path,
                output / "mcu_plan.bin",
                before_path,
                ack_path,
                after_path,
                receipt_path,
                reobserved_path,
                replacement_path,
            )
        },
        "limitation": (
            "This deterministic fixture validates transaction semantics only; it is not "
            "target-vehicle MCU, cleaning-effect, perception, timing, or S100P evidence."
        ),
    }
    report_path = output / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
