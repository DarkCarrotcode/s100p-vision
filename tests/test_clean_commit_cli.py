from __future__ import annotations

import json
from pathlib import Path

import pytest

from sanitation_vision.cli import build_parser, commit_cleaning
from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.mcu import ACK_FRAME_SIZE, encode_ack
from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig


def _artifacts(tmp_path: Path):
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=6.0,
        height_m=4.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-2.0,
        litter_confirmation_hits=2,
    ))
    for timestamp in (0.0, 0.1):
        grid.update_litter(
            [(3.0, 0.0)], label="litter", score=0.8, timestamp_s=timestamp
        )
    planner = EnergyAwarePlanner(
        grid,
        PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            minimum_litter_observations=2,
            cleaning_radius_m=0.5,
        ),
    )
    plan = planner.plan(Pose2D(0.5, 0.0, 0.0))
    # This residual/new observation arrived after the plan snapshot. It lies
    # inside the cleaner radius but must not be erased by the older completion.
    grid.update_litter(
        [(3.35, 0.0)], label="litter", score=0.9, timestamp_s=0.2
    )
    grid_path = tmp_path / "grid.npz"
    plan_path = tmp_path / "plan.json"
    ack_path = tmp_path / "acks.bin"
    grid.save(str(grid_path))
    plan_payload = plan.to_dict()
    plan_path.write_text(json.dumps(plan_payload), encoding="utf-8")
    checkpoint = next(
        command for command in plan.commands
        if command["action"] == "target_reached"
    )
    frames = []
    for command in plan.commands:
        if command["action"] == "target_reached":
            continue
        frames.append(encode_ack(
            plan.plan_id,
            command["id"],
            command["action"],
            cleaning=bool(command.get("cleaning", False)),
        ))
        if command["id"] == checkpoint["ack_after_command_id"]:
            break
    ack_path.write_bytes(b"".join(frames))
    return grid_path, plan_path, ack_path, plan, grid


def test_target_vehicle_clean_commit_requires_and_verifies_binary_ack(tmp_path: Path) -> None:
    grid_path, plan_path, ack_path, plan, before = _artifacts(tmp_path)
    output = tmp_path / "after.npz"
    args = build_parser().parse_args([
        "clean-commit",
        "--grid", str(grid_path),
        "--plan", str(plan_path),
        "--ack-log", str(ack_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(output),
    ])
    commit_cleaning(args)
    after = SemanticOccupancyGrid.load(str(output))
    old_cell = after.world_to_cell(3.0, 0.0)
    new_cell = after.world_to_cell(3.35, 0.0)
    assert old_cell is not None and new_cell is not None
    assert after.litter_score[old_cell] == 0.0
    assert after.litter_score[new_cell] > 0.0
    assert after.revision > before.revision
    receipt = json.loads(
        output.with_suffix(".npz.commit.json").read_text(encoding="utf-8")
    )
    assert receipt["schema"] == "sanitation-cleaning-commit/1"
    assert receipt["plan_id"] == plan.plan_id
    assert receipt["ack_log"]["sha256"]
    assert receipt["committed"][0]["cleared_cells"] > 0


def test_target_vehicle_clean_commit_rejects_manual_target_and_overwrite(
    tmp_path: Path,
) -> None:
    grid_path, plan_path, _, plan, _ = _artifacts(tmp_path)
    output = tmp_path / "after.npz"
    args = build_parser().parse_args([
        "clean-commit",
        "--grid", str(grid_path),
        "--plan", str(plan_path),
        "--target-id", str(plan.legs[0].target.target_id),
        "--evidence-scope", "target_vehicle",
        "--output", str(output),
    ])
    with pytest.raises(ValueError, match="requires a binary --ack-log"):
        commit_cleaning(args)

    overwrite = build_parser().parse_args([
        "clean-commit",
        "--grid", str(grid_path),
        "--plan", str(plan_path),
        "--target-id", str(plan.legs[0].target.target_id),
        "--output", str(grid_path),
    ])
    with pytest.raises(ValueError, match="must not overwrite"):
        commit_cleaning(overwrite)


def test_clean_commit_rejects_ack_from_another_plan(tmp_path: Path) -> None:
    grid_path, plan_path, ack_path, _, _ = _artifacts(tmp_path)
    payload = bytearray(ack_path.read_bytes())
    # A valid foreign ACK is stronger than merely corrupting CRC.
    plan_payload = json.loads(plan_path.read_text(encoding="utf-8"))
    first = next(
        command for command in plan_payload["commands"]
        if command["action"] != "target_reached"
    )
    ack_path.write_bytes(
        encode_ack("1111111111111111", first["id"], first["action"])
        + bytes(payload[ACK_FRAME_SIZE:])
    )
    args = build_parser().parse_args([
        "clean-commit",
        "--grid", str(grid_path),
        "--plan", str(plan_path),
        "--ack-log", str(ack_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "after.npz"),
    ])
    with pytest.raises(ValueError, match="another plan"):
        commit_cleaning(args)


def test_clean_commit_rejects_replayed_ack_on_next_persisted_map(tmp_path: Path) -> None:
    grid_path, plan_path, ack_path, _, _ = _artifacts(tmp_path)
    first = tmp_path / "after_first.npz"
    args = build_parser().parse_args([
        "clean-commit",
        "--grid", str(grid_path),
        "--plan", str(plan_path),
        "--ack-log", str(ack_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(first),
    ])
    commit_cleaning(args)
    replay = build_parser().parse_args([
        "clean-commit",
        "--grid", str(first),
        "--plan", str(plan_path),
        "--ack-log", str(ack_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "after_replay.npz"),
    ])
    with pytest.raises(ValueError, match="already committed"):
        commit_cleaning(replay)


def test_clean_commit_rejects_plan_target_tampering(tmp_path: Path) -> None:
    grid_path, plan_path, ack_path, _, _ = _artifacts(tmp_path)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    payload["legs"][0]["target"]["x_m"] += 1.0
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    args = build_parser().parse_args([
        "clean-commit",
        "--grid", str(grid_path),
        "--plan", str(plan_path),
        "--ack-log", str(ack_path),
        "--evidence-scope", "target_vehicle",
        "--output", str(tmp_path / "after.npz"),
    ])
    with pytest.raises(ValueError, match="plan_id does not match"):
        commit_cleaning(args)
