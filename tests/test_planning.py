import json
import itertools
import math
import unittest

import numpy as np

from sanitation_vision.geometry import Pose2D
from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid
from sanitation_vision.planning import (
    DIRECTIONS, CleaningTarget, EnergyAwarePlanner, PlanLeg, PlannerConfig, RoutePlan,
)


class PlanningTests(unittest.TestCase):
    def make_grid(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=8.0, resolution_m=0.25,
            origin_x_m=-1.0, origin_y_m=-4.0,
        ))
        # A vertical wall forces a detour above or below it.
        for y_index in range(-6, 7):
            cell = grid.world_to_cell(2.0, y_index * 0.25)
            grid.static_log_odds[cell] = 5.0
        grid.update_litter([(4.0, 0.0)], label="leaf", score=1.0)
        return grid

    def test_planner_rejects_nonblocking_one_observation_map_configuration(self):
        grid = SemanticOccupancyGrid(GridConfig(occupied_probability=0.60))
        with self.assertRaisesRegex(
            ValueError,
            "grid occupied_probability must exceed planner obstacle_probability",
        ):
            EnergyAwarePlanner(grid, PlannerConfig(obstacle_probability=0.62))

    def test_route_avoids_obstacle_and_emits_mcu_commands(self):
        grid = self.make_grid()
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            # update_litter(point) writes a 3x3 contact footprint on this
            # 0.25 m grid; 0.40 m genuinely covers its 0.354 m corner radius.
            extra_clearance_m=0.0, cleaning_radius_m=0.4,
        ))
        plan = planner.plan(Pose2D(0.0, 0.0, 0.0))
        self.assertEqual(len(plan.legs), 1)
        self.assertGreater(plan.path_length_m, 4.0)
        self.assertGreater(plan.total_turn_deg, 0.0)
        self.assertGreater(plan.estimated_energy_wh, 0.0)
        self.assertEqual(plan.legs[0].waypoints_xy_m[0], (0.0, 0.0))
        geometric_length = sum(
            math.dist(a, b)
            for leg in plan.legs
            for a, b in zip(leg.waypoints_xy_m, leg.waypoints_xy_m[1:])
        )
        self.assertAlmostEqual(plan.path_length_m, geometric_length, places=9)
        actions = [command["action"] for command in plan.commands]
        self.assertIn("turn", actions)
        self.assertIn("drive", actions)
        self.assertEqual(len(plan.plan_id), 16)
        self.assertEqual(plan.to_dict()["protocol_version"], "sanitation-mcu/1")
        restored = type(plan).from_dict(plan.to_dict())
        self.assertEqual(restored.plan_id, plan.plan_id)
        self.assertEqual(restored.legs[0].target, plan.legs[0].target)
        self.assertEqual(restored.speed_profile["schema"], "sanitation-speed-profile/1")
        self.assertTrue(all("timeout_s" in command for command in plan.commands))
        self.assertIn("set_cleaner", actions)
        self.assertEqual(actions[-1], "stop")
        for cell in plan.legs[0].cells:
            self.assertFalse(planner.blocked[cell])

    def test_route_cannot_pass_between_sparse_contacts_of_one_wide_obstacle(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=8.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-4.0,
        ))
        grid.update_obstacle(
            (1.0, 0.0),
            [(4.0, -2.0), (4.0, 0.0), (4.0, 2.0)],
            dynamic=False,
            label="wide_barrier",
            score=0.95,
            timestamp_s=0.0,
        )
        for timestamp in (0.0, 0.5):
            grid.update_litter(
                [(7.0, 0.0)], label="litter", score=0.9,
                timestamp_s=timestamp,
            )
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.2,
            safety_margin_m=0.2,
            extra_clearance_m=0.0,
            cleaning_radius_m=0.3,
            minimum_litter_observations=2,
            route_search_mode="exact",
        ))
        plan = planner.plan(Pose2D(1.0, 0.0, 0.0))
        self.assertEqual(len(plan.legs), 1)
        self.assertGreater(plan.total_turn_deg, 1.0)
        self.assertGreater(plan.path_length_m, 6.5)
        self.assertTrue(all(not planner.blocked[cell] for cell in plan.legs[0].cells))

    def test_smoothing_cannot_reintroduce_diagonal_corner_cutting(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=6.0,
            height_m=6.0,
            resolution_m=1.0,
            origin_x_m=0.0,
            origin_y_m=0.0,
        ))
        # The diagonal cells themselves are free, but the two orthogonal cells
        # touching their shared corner are occupied. A* rejects this transition;
        # the smoother must not restore it as a straight MCU drive segment.
        grid.static_log_odds[1, 2] = 5.0
        grid.static_log_odds[2, 1] = 5.0
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            extra_clearance_m=0.0,
        ))

        self.assertFalse(planner._line_free((1, 1), (2, 2)))
        raw_detour = [
            (1, 1), (0, 1), (0, 2), (0, 3),
            (1, 3), (2, 3), (2, 2),
        ]
        smoothed = planner._smooth(raw_detour)

        for a, b in zip(smoothed, smoothed[1:]):
            self.assertTrue(planner._line_free(a, b))
        self.assertGreater(len(smoothed), 2)

    def test_low_score_accepted_barrier_forces_route_detour(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=8.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-4.0,
        ))
        grid.update_obstacle(
            (1.0, 0.0),
            [(4.0, -2.0), (4.0, 0.0), (4.0, 2.0)],
            dynamic=False,
            label="accepted_low_score_barrier",
            score=0.20,
            timestamp_s=0.0,
        )
        for timestamp in (0.0, 0.5):
            grid.update_litter(
                [(7.0, 0.0)], label="litter", score=0.9,
                timestamp_s=timestamp,
            )
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.2,
            safety_margin_m=0.2,
            extra_clearance_m=0.0,
            cleaning_radius_m=0.3,
            minimum_litter_observations=2,
            route_search_mode="exact",
        ))
        plan = planner.plan(Pose2D(1.0, 0.0, 0.0))
        barrier_center = grid.world_to_cell(4.0, 0.0)
        self.assertGreater(float(grid.probabilities(False)[barrier_center]), 0.62)
        self.assertTrue(planner.blocked[barrier_center])
        self.assertEqual(len(plan.legs), 1)
        self.assertGreater(plan.total_turn_deg, 1.0)
        self.assertGreater(plan.path_length_m, 6.5)
        self.assertTrue(all(not planner.blocked[cell] for cell in plan.legs[0].cells))

    def test_higher_litter_score_can_win_target_choice(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=8.0, resolution_m=0.25,
            origin_x_m=-1.0, origin_y_m=-4.0,
        ))
        grid.update_litter([(1.0, 0.0)], label="paper", score=0.5)
        for _ in range(5):
            grid.update_litter([(1.3, 1.0)], label="leaf", score=1.0)
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            target_reward_weight=3.0,
        ))
        plan = planner.plan(Pose2D(0.0, 0.0, 0.0))
        self.assertGreaterEqual(len(plan.legs), 2)
        self.assertGreater(plan.legs[0].target.score, plan.legs[1].target.score)

    def test_large_leaf_footprint_becomes_multiple_coverage_targets(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=6.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=0.0,
        ))
        grid.update_litter_polygon(
            [(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (1.0, 3.0)],
            label="leaf", score=0.9,
        )
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            cleaning_radius_m=0.35, maximum_targets=24,
        ))
        targets = planner.extract_targets()
        self.assertGreater(len(targets), 4)
        self.assertTrue(all(target.cell_count > 0 for target in targets))

    def test_target_split_uses_physical_cleaning_radius_without_cell_round_up(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=3.0,
            height_m=3.0,
            resolution_m=0.1,
            origin_x_m=0.0,
            origin_y_m=0.0,
        ))
        for cell in ((10, 10), (10, 11)):
            grid.litter_score[cell] = 1.0
            grid.litter_hits[cell] = 1
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            extra_clearance_m=0.0,
            cleaning_radius_m=0.01,
        ))

        targets = planner.extract_targets()

        self.assertEqual(len(targets), 2)
        self.assertTrue(all(target.cell_count == 1 for target in targets))

    def test_adjacent_service_centers_merge_only_when_all_assigned_cells_are_covered(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0,
            height_m=4.0,
            resolution_m=0.1,
            origin_x_m=0.0,
            origin_y_m=0.0,
        ))
        first_cell = (20, 15)
        second_cell = (20, 16)
        first_xy = grid.cell_to_world(*first_cell)
        second_xy = grid.cell_to_world(*second_cell)
        targets = [
            CleaningTarget(0, *first_cell, *first_xy, 1.0, 2),
            CleaningTarget(1, *second_cell, *second_xy, 1.0, 2),
        ]
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            extra_clearance_m=0.0,
            cleaning_radius_m=0.11,
            route_search_mode="exact",
            route_exact_max_targets=2,
        ))
        planner.extract_targets = lambda: targets
        planner._target_service_cells = {
            0: frozenset({first_cell, (20, 14)}),
            1: frozenset({second_cell, (20, 17)}),
        }

        plan = planner.plan(Pose2D(1.0, first_xy[1], 0.0))

        self.assertEqual(len(plan.legs), 2)
        self.assertEqual({leg.target.target_id for leg in plan.legs}, {0, 1})
        self.assertTrue(all(leg.target.cell_count == 2 for leg in plan.legs))
        self.assertAlmostEqual(sum(leg.target.score for leg in plan.legs), 2.0)

    def test_realtime_target_cap_defers_but_does_not_silently_drop_targets(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=12.0, height_m=5.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-2.5,
        ))
        for index in range(7):
            grid.update_litter(
                [(1.0 + index * 1.25, 0.0)],
                label="litter", score=0.9 - index * 0.01,
            )
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            cleaning_radius_m=0.01, maximum_targets=3,
            route_search_mode="auto", route_exact_max_targets=2,
        ))
        extracted = planner.extract_targets()
        self.assertGreater(len(extracted), 7)
        total_targets = len(extracted)
        plan = planner.plan(Pose2D(0.5, 0.0, 0.0))
        self.assertEqual(len(plan.legs), 3)
        self.assertEqual(len(plan.deferred_target_ids), total_targets - 3)
        self.assertFalse(set(plan.deferred_target_ids) & {
            leg.target.target_id for leg in plan.legs
        })
        self.assertEqual(plan.route_search["mapped_target_count"], total_targets)
        self.assertEqual(plan.route_search["selected_target_count"], 3)
        self.assertEqual(plan.route_search["deferred_target_count"], total_targets - 3)
        payload = plan.to_dict()
        self.assertEqual(payload["summary"]["deferred_targets"], total_targets - 3)
        self.assertEqual(payload["summary"]["mapped_targets"], total_targets)
        self.assertEqual(payload["summary"]["selected_targets"], 3)
        self.assertEqual(payload["deferred_target_ids"], plan.deferred_target_ids)
        self.assertEqual(len(payload["deferred_targets"]), total_targets - 3)
        restored = RoutePlan.from_dict(payload)
        self.assertEqual(restored.deferred_target_ids, plan.deferred_target_ids)

        tampered = plan.to_dict()
        tampered["deferred_targets"][0]["x_m"] += 0.25
        with self.assertRaisesRegex(ValueError, "plan_id does not match"):
            RoutePlan.from_dict(tampered)
        inconsistent = plan.to_dict()
        inconsistent["deferred_target_ids"] = inconsistent["deferred_target_ids"][:-1]
        with self.assertRaisesRegex(ValueError, "do not match"):
            RoutePlan.from_dict(inconsistent)
        false_accounting = plan.to_dict()
        false_accounting["route_search"]["mapped_target_count"] -= 1
        with self.assertRaisesRegex(ValueError, "accounting is inconsistent"):
            RoutePlan.from_dict(false_accounting)

    def test_realtime_target_limits_must_be_positive(self):
        grid = self.make_grid()
        for field in ("maximum_targets", "candidate_targets", "route_beam_width"):
            values = {field: 0}
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "must be at least one"):
                    EnergyAwarePlanner(grid, PlannerConfig(**values))

    def test_unreachable_high_score_targets_do_not_starve_reachable_batch(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0,
            height_m=4.0,
            resolution_m=0.1,
            origin_x_m=0.0,
            origin_y_m=-2.0,
        ))
        wall_col = grid.world_to_cell(5.0, 0.0)[1]
        grid.static_log_odds[:, wall_col] = 5.0
        for x_m, y_m, score in (
            (8.0, -0.7, 1.0),
            (8.0, 0.7, 0.9),
            (2.0, -0.7, 0.6),
            (3.0, 0.7, 0.5),
        ):
            cell = grid.world_to_cell(x_m, y_m)
            assert cell is not None
            grid.litter_score[cell] = score
            grid.litter_hits[cell] = 1
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            extra_clearance_m=0.0,
            cleaning_radius_m=0.15,
            maximum_targets=2,
            route_search_mode="exact",
            route_exact_max_targets=2,
        ))
        extracted = planner.extract_targets()
        self.assertTrue(all(target.x_m > 5.0 for target in extracted[:2]))

        plan = planner.plan(Pose2D(1.0, 0.0, 0.0))

        self.assertEqual(len(plan.legs), 2)
        self.assertTrue(all(leg.target.x_m < 5.0 for leg in plan.legs))
        self.assertEqual(
            set(plan.unreachable_target_ids),
            {target.target_id for target in extracted[:2]},
        )
        self.assertEqual(plan.deferred_targets, [])
        self.assertEqual(plan.route_search["mapped_target_count"], 4)
        self.assertEqual(plan.route_search["selected_target_count"], 2)
        self.assertEqual(plan.route_search["deferred_target_count"], 0)
        self.assertEqual(plan.route_search["precheck_unreachable_target_count"], 2)
        self.assertTrue(plan.route_search["reachability_precheck_applied"])
        restored = RoutePlan.from_dict(plan.to_dict())
        self.assertEqual(restored.unreachable_target_ids, plan.unreachable_target_ids)

    def test_litter_outside_cleaner_reach_is_reported_unreachable_not_silently_serviced(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=0.0,
        ))
        center = grid.world_to_cell(2.0, 2.0)
        assert center is not None
        row, col = center
        grid.litter_score[row, col] = 1.0
        grid.litter_hits[row, col] = 2
        grid.static_log_odds[row - 2 : row + 3, col - 2 : col + 3] = 5.0
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            cleaning_radius_m=0.19,
            minimum_litter_observations=2,
        ))
        targets = planner.extract_targets()
        self.assertEqual(len(targets), 1)
        self.assertTrue(planner.blocked[targets[0].row, targets[0].col])
        plan = planner.plan(Pose2D(0.5, 0.5, 0.0))
        self.assertEqual(plan.legs, [])
        self.assertEqual(plan.unreachable_target_ids, [targets[0].target_id])

    def test_requires_multiple_observations_and_clears_only_after_feedback(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=5.0, height_m=5.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-2.5,
        ))
        point = (2.0, 0.0)
        grid.update_litter([point], label="litter", score=0.8)
        config = PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            minimum_litter_observations=2, cleaning_radius_m=0.25,
        )
        self.assertEqual(EnergyAwarePlanner(grid, config).extract_targets(), [])
        grid.update_litter([point], label="litter", score=0.8)
        planner = EnergyAwarePlanner(grid, config)
        plan = planner.plan(Pose2D(0.5, 0.0, 0.0))
        self.assertEqual(len(plan.legs), 1)
        self.assertGreater(grid.litter_score.max(), 0.0)
        feedback = planner.apply_cleaning_feedback(plan, [plan.legs[0].target.target_id])
        self.assertGreater(feedback[0]["cleared_cells"], 0)
        self.assertEqual(EnergyAwarePlanner(grid, config).extract_targets(), [])

    def test_rejects_cleaning_feedback_for_unknown_target(self):
        grid = self.make_grid()
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
        ))
        plan = planner.plan(Pose2D(0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            planner.apply_cleaning_feedback(plan, [9999])

    def test_target_checkpoint_is_bound_to_last_cleaning_drive_ack(self):
        grid = self.make_grid()
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
        ))
        plan = planner.plan(Pose2D(0.0, 0.0, 0.0))
        checkpoints = [
            command for command in plan.commands
            if command["action"] == "target_reached"
        ]
        self.assertTrue(checkpoints)
        by_id = {command["id"]: command for command in plan.commands}
        for checkpoint in checkpoints:
            self.assertTrue(checkpoint["commit_eligible"])
            drive = by_id[checkpoint["ack_after_command_id"]]
            self.assertEqual(drive["action"], "drive")
            self.assertTrue(drive["cleaning"])

    def test_newer_litter_observation_is_not_erased_by_old_plan_feedback(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=5.0, height_m=5.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-2.5,
        ))
        for timestamp in (0.0, 0.1):
            grid.update_litter(
                [(2.0, 0.0)], label="litter", score=0.8,
                timestamp_s=timestamp,
            )
        config = PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            minimum_litter_observations=2, cleaning_radius_m=0.5,
        )
        planner = EnergyAwarePlanner(grid, config)
        plan = planner.plan(Pose2D(0.5, 0.0, 0.0))
        grid.update_litter(
            [(2.35, 0.0)], label="litter", score=0.9,
            timestamp_s=0.2,
        )
        planner.apply_cleaning_feedback(
            plan, [plan.legs[0].target.target_id], commit_id="ack-1"
        )
        newer = grid.world_to_cell(2.35, 0.0)
        assert newer is not None
        self.assertGreater(grid.litter_score[newer], 0.0)

    def test_plan_identity_binds_target_coordinates_waypoints_and_cleaning_radius(self):
        grid = self.make_grid()
        plan = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
        )).plan(Pose2D(0.0, 0.0, 0.0))
        payload = plan.to_dict()
        RoutePlan.from_dict(payload).verify_plan_id()
        for mutate in (
            lambda row: row["legs"][0]["target"].__setitem__("x_m", 99.0),
            lambda row: row["legs"][0]["waypoints_xy_m"][0].__setitem__(0, 99.0),
            lambda row: row.__setitem__("cleaning_radius_m", 9.0),
        ):
            changed = json.loads(json.dumps(payload))
            mutate(changed)
            with self.assertRaisesRegex(ValueError, "plan_id does not match"):
                RoutePlan.from_dict(changed)

    def test_cautious_speed_checks_entire_smoothed_segment(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0, height_m=4.0, resolution_m=0.25,
            origin_x_m=0.0, origin_y_m=0.0,
        ))
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0, extra_clearance_m=0.0,
        ))
        planner.near_obstacle[8, 8] = True
        self.assertTrue(planner._segment_requires_caution((8, 2), (8, 12)))
        self.assertFalse(planner._segment_requires_caution((4, 2), (4, 12)))

    def test_long_segment_uses_cautious_speed_only_inside_local_near_zone(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=12.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-2.0,
        ))
        for _ in range(2):
            grid.update_litter([(10.0, 0.0)], label="litter", score=0.9)
        config = PlannerConfig(
            vehicle_radius_m=0.0,
            safety_margin_m=0.0,
            extra_clearance_m=0.0,
            minimum_litter_observations=2,
            cleaning_radius_m=0.25,
            cruise_speed_mps=1.2,
            cautious_speed_mps=0.4,
            cleaning_speed_mps=0.4,
            clean_lead_m=0.8,
        )
        planner = EnergyAwarePlanner(grid, config)
        for x_m in (4.8, 4.9, 5.0, 5.1, 5.2):
            cell = grid.world_to_cell(x_m, 0.0)
            planner.near_obstacle[cell] = True
        plan = planner.plan(Pose2D(1.0, 0.0, 0.0))
        drives = [command for command in plan.commands if command["action"] == "drive"]
        speeds = {command["speed_mps"] for command in drives}
        self.assertEqual(speeds, {0.4, 1.2})
        self.assertAlmostEqual(sum(command["distance_m"] for command in drives), plan.path_length_m, places=9)
        self.assertAlmostEqual(
            sum(command["distance_m"] for command in drives if command["cleaning"]),
            0.8,
            places=9,
        )
        self.assertLess(plan.estimated_time_s, plan.path_length_m / config.cautious_speed_mps)
        cautious_distance = sum(
            command["distance_m"] for command in drives
            if command["speed_mps"] == config.cautious_speed_mps
        )
        preview_distance = max(
            command["near_obstacle_start_m"] or 0.0 for command in drives
        )
        self.assertGreaterEqual(preview_distance, planner.cautious_braking_preview_m())
        noncleaning_cautious_distance = sum(
            command["distance_m"] for command in drives
            if command["speed_mps"] == config.cautious_speed_mps and not command["cleaning"]
        )
        self.assertLess(noncleaning_cautious_distance, 2.0)
        self.assertLess(cautious_distance, 3.0)
        self.assertTrue(any(command["near_obstacle_start_m"] is not None for command in drives))
        self.assertTrue(all(
            command["distance_m"] >= config.cautious_gap_merge_m
            for command in drives
        ))

    def test_motion_profile_rejects_unphysical_configuration(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=0.0,
        ))
        invalid = (
            PlannerConfig(cruise_speed_mps=0.0),
            PlannerConfig(cruise_speed_mps=0.4, cautious_speed_mps=0.5),
            PlannerConfig(cruise_speed_mps=0.4, cleaning_speed_mps=0.5),
            PlannerConfig(cautious_deceleration_mps2=0.0),
            PlannerConfig(speed_command_latency_s=-0.1),
            PlannerConfig(clean_lead_m=-0.1),
        )
        for config in invalid:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    EnergyAwarePlanner(grid, config)

    def test_cleaning_drive_is_capped_without_slowing_open_road_cruise(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-2.0,
        ))
        for _ in range(2):
            grid.update_litter([(7.0, 0.0)], label="leaf", score=0.9)
        config = PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0,
            minimum_litter_observations=2, cleaning_radius_m=0.25,
            cruise_speed_mps=1.2, cautious_speed_mps=0.6,
            cleaning_speed_mps=0.35, clean_lead_m=0.8,
        )
        plan = EnergyAwarePlanner(grid, config).plan(Pose2D(1.0, 0.0, 0.0))
        drives = [command for command in plan.commands if command["action"] == "drive"]
        self.assertTrue(any(not command["cleaning"] and command["speed_mps"] == 1.2 for command in drives))
        self.assertTrue(any(command["cleaning"] for command in drives))
        self.assertTrue(all(
            command["speed_mps"] <= 0.35 for command in drives if command["cleaning"]
        ))

    def test_random_speed_zone_patterns_preserve_segment_distance_and_metadata(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=20.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-2.0,
        ))
        rng = np.random.default_rng(20260904)
        start, end = (1.03, 0.02), (18.07, 0.02)
        distance = math.dist(start, end)
        for case in range(50):
            planner = EnergyAwarePlanner(grid, PlannerConfig(
                vehicle_radius_m=0.0, safety_margin_m=0.0,
                cautious_gap_merge_m=0.30,
            ))
            row = grid.world_to_cell(*start)[0]
            selected = rng.random(grid.cols) < 0.08
            planner.near_obstacle[row, selected] = True
            cleaning_start = distance - 0.8 if case % 2 else None
            chunks = planner._segment_drive_chunks(
                start, end, cleaning_start_m=cleaning_start
            )
            self.assertAlmostEqual(sum(chunk[0] for chunk in chunks), distance, places=9)
            self.assertTrue(all(chunk[0] > 0.0 for chunk in chunks))
            for length, _, cautious, zone, near_start in chunks:
                self.assertIn(zone, {"cruise", "braking_preview", "near_obstacle", "gap_merge"})
                self.assertEqual(cautious, zone != "cruise")
                if near_start is not None:
                    self.assertGreaterEqual(near_start, 0.0)
                    self.assertLessEqual(near_start, length)

    def test_clean_lead_spans_short_final_segment_and_charges_cleaner_during_turn(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=-1.0, origin_y_m=-1.0,
        ))
        target = CleaningTarget(0, 12, 20, 1.0, 0.2, 1.0, 1)

        def build(cleaner_power_w: float) -> tuple[EnergyAwarePlanner, RoutePlan]:
            config = PlannerConfig(
                vehicle_radius_m=0.0, safety_margin_m=0.0,
                cruise_speed_mps=1.0, cautious_speed_mps=0.5,
                cleaning_speed_mps=0.5, clean_lead_m=0.8,
                angular_speed_deg_s=90.0,
                cleaner_power_w=cleaner_power_w,
            )
            planner = EnergyAwarePlanner(grid, config)
            plan = RoutePlan(
                start=Pose2D(0.0, 0.0, 0.0),
                source_map_revision=grid.revision,
                safety_envelope=planner.safety_envelope.to_dict(),
                speed_profile=planner._speed_profile_dict(),
                legs=[PlanLeg(
                    target=target,
                    cells=[],
                    waypoints_xy_m=[(0.0, 0.0), (1.0, 0.0), (1.0, 0.2)],
                    search_cost=0.0,
                )],
            )
            planner._build_commands(plan)
            return planner, plan

        _, plan = build(180.0)
        _, no_cleaner_power = build(0.0)
        cleaning_drives = [
            command for command in plan.commands
            if command["action"] == "drive" and command["cleaning"]
        ]
        self.assertAlmostEqual(
            sum(command["distance_m"] for command in cleaning_drives), 0.8, places=9
        )
        self.assertEqual(len(cleaning_drives), 2)
        actions = [command["action"] for command in plan.commands]
        turn_index = actions.index("turn")
        self.assertTrue(any(
            command["action"] == "drive" and command["cleaning"]
            for command in plan.commands[:turn_index]
        ))
        cleaning_drive_time = sum(
            command["distance_m"] / command["speed_mps"] for command in cleaning_drives
        )
        cleaner_on_turn_time = 90.0 / 90.0
        expected_increment = 180.0 * (cleaning_drive_time + cleaner_on_turn_time) / 3600.0
        self.assertAlmostEqual(
            plan.estimated_energy_wh - no_cleaner_power.estimated_energy_wh,
            expected_increment,
            places=9,
        )

    def test_obstacle_inflation_accounts_for_occupied_cell_area(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=0.0,
        ))
        obstacle = grid.world_to_cell(2.0, 2.0)
        self.assertIsNotNone(obstacle)
        grid.static_log_odds[obstacle] = 5.0
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.35, safety_margin_m=0.25,
            extra_clearance_m=0.0,
        ))
        row, col = obstacle
        # Six cells cover only the centre-to-centre radius.  The seventh cell
        # is deliberately blocked to account for the occupied cell's area.
        self.assertTrue(planner.blocked[row, col + 7])
        self.assertFalse(planner.blocked[row, col + 8])

    def test_beam_route_reduces_nearest_neighbor_backtracking(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=24.0, height_m=24.0, resolution_m=0.25,
            origin_x_m=-12.0, origin_y_m=-12.0,
        ))
        targets = []
        for target_id, point in enumerate(((5, 8), (4, 3), (5, -1), (2, -8))):
            row, col = grid.world_to_cell(*point)
            x_m, y_m = grid.cell_to_world(row, col)
            targets.append(CleaningTarget(target_id, row, col, x_m, y_m, 1.0, 1))

        def make_planner(width):
            planner = EnergyAwarePlanner(grid, PlannerConfig(
                vehicle_radius_m=0.0, safety_margin_m=0.0, extra_clearance_m=0.0,
                cleaning_radius_m=0.01, candidate_targets=8, route_beam_width=width,
                route_search_mode="beam",
                target_reward_weight=0.0, time_priority_wh_per_s=0.0,
                turn_cost_per_rad=0.0, unknown_cost_per_m=0.0,
                near_obstacle_cost_per_m=0.0, turn_energy_wh_per_rad=0.0,
                idle_power_w=0.0, cleaner_power_w=0.0,
            ))
            planner.extract_targets = lambda: targets
            return planner

        greedy = make_planner(1).plan(Pose2D(0.0, 0.0, 0.0))
        optimized = make_planner(24).plan(Pose2D(0.0, 0.0, 0.0))
        self.assertEqual(len(greedy.legs), 4)
        self.assertEqual(len(optimized.legs), 4)
        self.assertLess(optimized.path_length_m, greedy.path_length_m * 0.9)
        self.assertLess(optimized.estimated_energy_wh, greedy.estimated_energy_wh * 0.9)

    def test_beam_pruning_uses_executable_energy_not_nearest_astar_cost(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.25,
            origin_x_m=-4.0, origin_y_m=-3.0,
        ))
        targets = []
        for target_id, point in enumerate(((-1.0, 0.0), (2.0, 0.0))):
            row, col = grid.world_to_cell(*point)
            x_m, y_m = grid.cell_to_world(row, col)
            targets.append(CleaningTarget(target_id, row, col, x_m, y_m, 1.0, 1))
        config = PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0, extra_clearance_m=0.0,
            cleaning_radius_m=0.01, candidate_targets=8, route_beam_width=1,
            route_search_mode="beam",
            target_reward_weight=0.0, time_priority_wh_per_s=0.0,
            turn_cost_per_rad=0.0, unknown_cost_per_m=0.0,
            near_obstacle_cost_per_m=0.0, turn_energy_wh_per_rad=2.0,
            idle_power_w=0.0, cleaner_power_w=0.0,
        )
        planner = EnergyAwarePlanner(grid, config)
        planner.extract_targets = lambda: targets
        start = Pose2D(0.0, 0.0, 0.0)
        optimized = planner.plan(start)

        # Pure A* distance ranks the one-metre target behind the vehicle first.
        # The executable objective instead avoids a needless 180° out-and-back
        # pair and visits the two-metre target straight ahead first.
        self.assertEqual(optimized.legs[0].target.target_id, 1)
        self.assertEqual(optimized.route_search["schema"], "sanitation-route-search/2")
        self.assertIn("partial_energy_wh", optimized.route_search["beam_ranking"])

        cell = grid.world_to_cell(start.x_m, start.y_m)
        heading = planner._heading_index(start.yaw_deg)
        legacy_legs = []
        for index, target in enumerate((targets[0], targets[1])):
            cells, search_cost = planner._astar(cell, heading, (target.row, target.col))
            waypoints = [grid.cell_to_world(row, col) for row, col in cells]
            if index == 0:
                waypoints[0] = (start.x_m, start.y_m)
            legacy_legs.append(PlanLeg(target, cells, waypoints, search_cost))
            dr = cells[-1][0] - cells[-2][0]
            dc = cells[-1][1] - cells[-2][1]
            heading = min(
                range(8),
                key=lambda direction: (DIRECTIONS[direction][0] - np.sign(dr)) ** 2
                + (DIRECTIONS[direction][1] - np.sign(dc)) ** 2,
            )
            cell = cells[-1]
        legacy = RoutePlan(start=start, legs=legacy_legs)
        planner._build_commands(legacy)
        self.assertLess(optimized.estimated_energy_wh, legacy.estimated_energy_wh * 0.75)

    def test_exact_route_matches_bruteforce_objective_and_beats_beam_four(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=24.0, height_m=24.0, resolution_m=0.25,
            origin_x_m=-12.0, origin_y_m=-12.0,
        ))
        targets = []
        for target_id, point in enumerate(((5, 8), (4, 3), (5, -1), (2, -8))):
            row, col = grid.world_to_cell(*point)
            x_m, y_m = grid.cell_to_world(row, col)
            targets.append(CleaningTarget(target_id, row, col, x_m, y_m, 1.0, 1))
        common = dict(
            vehicle_radius_m=0.0, safety_margin_m=0.0, extra_clearance_m=0.0,
            cleaning_radius_m=0.01, candidate_targets=8, route_beam_width=4,
            target_reward_weight=0.0, time_priority_wh_per_s=0.02,
            turn_cost_per_rad=0.0, unknown_cost_per_m=0.0,
            near_obstacle_cost_per_m=0.0,
        )

        def make_planner(mode):
            planner = EnergyAwarePlanner(grid, PlannerConfig(route_search_mode=mode, **common))
            planner.extract_targets = lambda: targets
            return planner

        start = Pose2D(0.0, 0.0, 0.0)
        beam = make_planner("beam").plan(start)
        exact_planner = make_planner("exact")
        exact = exact_planner.plan(start)

        brute_force_objectives = []
        for order in itertools.permutations(targets):
            cell = grid.world_to_cell(start.x_m, start.y_m)
            heading = exact_planner._heading_index(start.yaw_deg)
            legs = []
            valid = True
            for target in order:
                result = exact_planner._astar(cell, heading, (target.row, target.col))
                if result is None:
                    valid = False
                    break
                cells, search_cost = result
                dr = cells[-1][0] - cells[-2][0]
                dc = cells[-1][1] - cells[-2][1]
                heading = min(
                    range(8),
                    key=lambda index: (DIRECTIONS[index][0] - np.sign(dr)) ** 2
                    + (DIRECTIONS[index][1] - np.sign(dc)) ** 2,
                )
                waypoints = [grid.cell_to_world(row, col) for row, col in cells]
                if not legs:
                    waypoints[0] = (start.x_m, start.y_m)
                legs.append(PlanLeg(target, cells, waypoints, search_cost))
                cell = cells[-1]
            if not valid:
                continue
            draft = RoutePlan(
                start=start,
                source_map_revision=grid.revision,
                source_map_lineage_id=grid.lineage_id,
                cleaning_radius_m=common["cleaning_radius_m"],
                safety_envelope=exact_planner.safety_envelope.to_dict(),
                speed_profile=exact_planner._speed_profile_dict(),
                legs=legs,
            )
            exact_planner._build_commands(draft)
            brute_force_objectives.append(
                draft.estimated_energy_wh
                + common["time_priority_wh_per_s"] * draft.estimated_time_s
            )

        self.assertAlmostEqual(exact.optimization_score, min(brute_force_objectives), places=9)
        self.assertLess(exact.optimization_score, beam.optimization_score)
        self.assertLess(exact.path_length_m, beam.path_length_m)
        self.assertEqual(exact.route_search["used_mode"], "exact")
        self.assertIn("exact_dynamic_programming", exact.route_search["optimality"])

    def test_auto_search_falls_back_to_beam_above_exact_limit(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=10.0, resolution_m=0.25,
            origin_x_m=-5.0, origin_y_m=-5.0,
        ))
        targets = []
        for target_id, point in enumerate(((1, 0), (2, 0), (3, 0))):
            row, col = grid.world_to_cell(*point)
            x_m, y_m = grid.cell_to_world(row, col)
            targets.append(CleaningTarget(target_id, row, col, x_m, y_m, 1.0, 1))
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0, extra_clearance_m=0.0,
            cleaning_radius_m=0.01, route_search_mode="auto",
            route_exact_max_targets=2,
        ))
        planner.extract_targets = lambda: targets
        plan = planner.plan(Pose2D(0.0, 0.0, 0.0))
        self.assertEqual(plan.route_search["requested_mode"], "auto")
        self.assertEqual(plan.route_search["used_mode"], "beam")
        self.assertEqual(
            plan.route_search["optimality"],
            "bounded_executable_objective_beam_heuristic",
        )
        self.assertIn("partial_energy_wh", plan.route_search["beam_ranking"])

    def test_explicit_exact_search_rejects_target_count_above_limit(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=10.0, resolution_m=0.25,
            origin_x_m=-5.0, origin_y_m=-5.0,
        ))
        targets = []
        for target_id, point in enumerate(((1, 0), (2, 0), (3, 0))):
            row, col = grid.world_to_cell(*point)
            x_m, y_m = grid.cell_to_world(row, col)
            targets.append(CleaningTarget(target_id, row, col, x_m, y_m, 1.0, 1))
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.0, safety_margin_m=0.0, extra_clearance_m=0.0,
            cleaning_radius_m=0.01, route_search_mode="exact",
            route_exact_max_targets=2,
        ))
        planner.extract_targets = lambda: targets
        with self.assertRaisesRegex(ValueError, "exceeds route_exact_max_targets"):
            planner.plan(Pose2D(0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
