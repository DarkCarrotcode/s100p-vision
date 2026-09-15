from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

from cleaner_vision.route_primitive_preview import (
    build_controller_primitive_preview,
    build_follow_route_preview_request,
    validate_controller_primitives,
)
from cleaner_vision.map_bridge import build_route_planning_preview_bundle
from cleaner_vision.vendor_runtime.geometry import Pose2D
from cleaner_vision.vendor_runtime.mapping import GridConfig, SemanticOccupancyGrid
from cleaner_vision.vendor_runtime.planning import EnergyAwarePlanner, PlannerConfig


def planning_fixture():
    grid = SemanticOccupancyGrid(GridConfig(
        width_m=8.0,
        height_m=6.0,
        resolution_m=0.1,
        origin_x_m=0.0,
        origin_y_m=-3.0,
        litter_confirmation_hits=2,
    ))
    for timestamp in (0.0, 0.5):
        grid.update_litter(
            [(5.0, 0.0)], label="fallen_leaf_patch", score=0.9,
            timestamp_s=timestamp,
        )
    obstacle = grid.world_to_cell(3.0, 0.0)
    assert obstacle is not None
    grid.static_log_odds[obstacle] = 5.0
    config = PlannerConfig(
        obstacle_probability=0.62,
        vehicle_radius_m=0.1,
        safety_margin_m=0.1,
        extra_clearance_m=0.05,
        minimum_litter_observations=2,
        cleaning_radius_m=0.2,
        route_search_mode="exact",
        route_exact_max_targets=4,
        cruise_speed_mps=0.8,
        cautious_speed_mps=0.35,
        cleaning_speed_mps=0.4,
    )
    return grid, config


def planned_route():
    grid, config = planning_fixture()
    return EnergyAwarePlanner(grid, config).plan(Pose2D(0.5, 0.0, 0.0))


class RoutePrimitivePreviewTests(unittest.TestCase):
    def test_one_planning_call_binds_route_primitives_and_0103_preview(self) -> None:
        grid, config = planning_fixture()
        bundle = build_route_planning_preview_bundle(
            grid,
            Pose2D(0.5, 0.0, 0.0),
            planner_config=config,
        )
        route = bundle["energy_route_preview"]
        controller = bundle["controller_primitive_preview"]
        request = bundle["follow_route_preview_request"]
        self.assertEqual(bundle["schema"], "cleaner.route-planning-preview-bundle/1.0")
        self.assertEqual(bundle["route_id"], route["plan_id"])
        self.assertEqual(bundle["route_id"], controller["route_id"])
        self.assertEqual(
            bundle["route_id"],
            request["plan"]["actions"][0]["parameters"]["route_id"],
        )
        self.assertEqual(bundle["full_plan_sha256"], route["full_plan_sha256"])
        self.assertEqual(
            bundle["full_plan_sha256"], controller["full_plan_sha256"]
        )
        self.assertEqual(bundle["map_lineage_id"], grid.lineage_id)
        self.assertEqual(bundle["map_revision"], grid.revision)
        self.assertFalse(bundle["execute"])
        self.assertFalse(bundle["confirmed"])
        self.assertFalse(bundle["motion_authorized"])
        self.assertIsNone(bundle["dispatch"])
        self.assertFalse(request["execute"])
        self.assertFalse(request["confirmed"])
        self.assertIn("turn", [item["action"] for item in controller["primitives"]])
        self.assertEqual(controller["primitives"][-1]["action"], "stop")

    def test_obstacle_avoiding_route_exposes_validated_preview_primitives(self) -> None:
        plan = planned_route()
        preview = build_controller_primitive_preview(plan)
        actions = [item["action"] for item in preview["primitives"]]
        self.assertIn("turn", actions)
        self.assertIn("drive", actions)
        self.assertIn("set_cleaner", actions)
        self.assertIn("target_reached", actions)
        self.assertEqual(actions[-1], "stop")
        self.assertFalse(preview["execute"])
        self.assertFalse(preview["confirmed"])
        self.assertFalse(preview["motion_authorized"])
        self.assertIsNone(preview["dispatch"])
        self.assertEqual(preview["route_id"], plan.plan_id)
        self.assertEqual(
            preview["validation"]["target_checkpoints"], len(plan.legs),
        )
        self.assertGreater(preview["estimated"]["energy_wh"], 0.0)
        self.assertIn(
            "target_vehicle_motion_profile_not_qualified",
            preview["execution_blockers"],
        )

    def test_follow_route_reuses_existing_0103_contract_without_dispatch(self) -> None:
        try:
            from cleaner_ai.actions import CommandAgent
            from cleaner_ai.mcu import McuGateway
        except ImportError:
            self.skipTest("run from integrated cleaner-ai plus cleaner-vision workspace")

        class NoSemantic:
            def infer(self, *_args, **_kwargs):
                raise AssertionError("structured route preview must not call Qwen")

        plan = planned_route()
        request = build_follow_route_preview_request(plan)
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            gateway = McuGateway(
                "jsonl", directory / "never-used.sock", directory / "commands.jsonl"
            )
            result = CommandAgent(NoSemantic(), gateway, "unused").process_structured(
                request["plan"],
                request_id=request["request_id"],
                source="vision_route_preview",
                execute=request["execute"],
                confirmed=request["confirmed"],
            )
            command = result["lower_controller_command"]
            self.assertEqual(command["protocol"], "cleaner.lower-command/1.0")
            self.assertEqual(command["actions"][0]["opcode"], "0x0103")
            self.assertEqual(
                command["actions"][0]["parameters"]["route_id"], plan.plan_id,
            )
            self.assertIs(command["preview"], True)
            self.assertIsNone(result["dispatch"])
            self.assertFalse((directory / "commands.jsonl").exists())

    def test_plan_identity_detects_command_tampering_first(self) -> None:
        plan = planned_route()
        drive = next(item for item in plan.commands if item["action"] == "drive")
        drive["speed_mps"] = -1.0
        with self.assertRaisesRegex(ValueError, "plan_id"):
            validate_controller_primitives(plan)

    def test_rehashed_invalid_actuator_state_still_fails_strict_validation(self) -> None:
        plan = planned_route()
        drive = next(
            item for item in plan.commands
            if item["action"] == "drive" and item["cleaning"] is True
        )
        drive["cleaning"] = False
        plan.plan_id = plan.computed_plan_id()
        with self.assertRaisesRegex(ValueError, "cleaning flag"):
            validate_controller_primitives(plan)

    def test_rehashed_checkpoint_cannot_depend_on_noncleaning_drive(self) -> None:
        plan = planned_route()
        checkpoint = next(
            item for item in plan.commands if item["action"] == "target_reached"
        )
        noncleaning = next(
            item for item in plan.commands
            if item["action"] == "drive" and item["cleaning"] is False
        )
        checkpoint["ack_after_command_id"] = noncleaning["id"]
        plan.plan_id = plan.computed_plan_id()
        with self.assertRaisesRegex(ValueError, "cleaning drive"):
            validate_controller_primitives(plan)

    def test_empty_target_map_has_one_safe_stop_primitive(self) -> None:
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=2.0, height_m=2.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=0.0,
        ))
        plan = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            extra_clearance_m=0.0,
        )).plan(Pose2D(0.5, 0.5, 0.0))
        preview = build_controller_primitive_preview(plan)
        self.assertEqual(
            preview["primitives"],
            [{
                "id": 0, "action": "stop", "requires_ack": True,
                "timeout_s": 2.0,
            }],
        )
        self.assertEqual(preview["validation"]["target_checkpoints"], 0)


if __name__ == "__main__":
    unittest.main()
