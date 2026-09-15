import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sanitation_vision.mapping import GridConfig, SemanticOccupancyGrid


class MappingTests(unittest.TestCase):
    def test_candidate_litter_is_not_a_planner_target_until_explicit_promotion(self):
        from sanitation_vision.planning import EnergyAwarePlanner, PlannerConfig

        grid = SemanticOccupancyGrid(GridConfig(
            width_m=8, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
            litter_confirmation_hits=2,
        ))
        for timestamp in (0.0, 0.5):
            grid.update_candidate_litter(
                [(3.0, 0.0)], label="candidate_plastic", score=0.8,
                timestamp_s=timestamp,
            )
        center = grid.world_to_cell(3.0, 0.0)
        self.assertIsNotNone(center)
        self.assertGreaterEqual(int(grid.candidate_litter_hits[center]), 2)
        self.assertEqual(float(grid.litter_score.max()), 0.0)
        planner = EnergyAwarePlanner(grid, PlannerConfig(
            vehicle_radius_m=0.1, safety_margin_m=0.1,
            minimum_litter_observations=2,
        ))
        self.assertEqual(planner.extract_targets(), [])

        with self.assertRaisesRegex(ValueError, "within_cleaner_capacity"):
            grid.promote_candidate_litter(
                (3.0, 0.0), 0.25, label="plastic", timestamp_s=0.6,
                traversable_surface=True, within_cleaner_capacity=False,
                hazard_clear=True, verification_source="near_field_gate_v1",
            )
        self.assertEqual(float(grid.litter_score.max()), 0.0)

        promoted = grid.promote_candidate_litter(
            (3.0, 0.0), 0.25, label="plastic", timestamp_s=0.6,
            traversable_surface=True, within_cleaner_capacity=True,
            hazard_clear=True, verification_source="near_field_gate_v1",
        )
        self.assertGreater(promoted, 0)
        self.assertGreater(len(planner.extract_targets()), 0)
        self.assertEqual(float(grid.candidate_litter_score.max()), 0.0)

    def test_candidate_hits_must_be_temporally_close_and_expire(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=5, height_m=5, resolution_m=0.1,
            origin_x_m=0, origin_y_m=0,
            litter_confirmation_hits=2,
            litter_confirmation_window_s=1.0,
            candidate_litter_ttl_s=2.0,
        ))
        grid.update_candidate_litter(
            [(2.0, 2.0)], label="candidate_litter", score=0.7, timestamp_s=0.0,
        )
        grid.update_candidate_litter(
            [(2.0, 2.0)], label="candidate_litter", score=0.7, timestamp_s=1.5,
        )
        center = grid.world_to_cell(2.0, 2.0)
        self.assertEqual(int(grid.candidate_litter_hits[center]), 1)
        self.assertEqual(grid.promote_candidate_litter(
            (2.0, 2.0), 0.2, label="litter", timestamp_s=1.6,
            traversable_surface=True, within_cleaner_capacity=True,
            hazard_clear=True, verification_source="test_gate",
        ), 0)
        self.assertGreater(grid.prune_candidate_litter(3.6), 0)
        self.assertEqual(float(grid.candidate_litter_score.max()), 0.0)

    def test_candidate_layer_round_trips_in_map_file(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=5, height_m=5, resolution_m=0.1, origin_x_m=0, origin_y_m=0,
        ))
        grid.update_candidate_litter(
            [(2.0, 2.0)], label="candidate_face_mask", score=0.9, timestamp_s=2.0,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_map.npz"
            grid.save(str(path))
            loaded = SemanticOccupancyGrid.load(str(path))
        np.testing.assert_array_equal(loaded.candidate_litter_hits, grid.candidate_litter_hits)
        np.testing.assert_allclose(loaded.candidate_litter_score, grid.candidate_litter_score)
        np.testing.assert_allclose(
            loaded.candidate_litter_last_seen_s,
            grid.candidate_litter_last_seen_s,
            equal_nan=True,
        )

    def test_leaf_polygon_fills_ground_footprint(self):
        grid = SemanticOccupancyGrid(GridConfig(width_m=4, height_m=4, resolution_m=0.1, origin_x_m=0, origin_y_m=0))
        grid.update_litter_polygon(
            [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)],
            label="leaf", score=0.8,
        )
        center = grid.world_to_cell(1.5, 1.5)
        self.assertIsNotNone(center)
        self.assertGreater(grid.litter_score[center], 0.79)
        self.assertGreater(grid.observations[-1]["filled_cells"], 80)

    def test_obstacle_and_litter_layers(self):
        grid = SemanticOccupancyGrid(GridConfig(width_m=10, height_m=10, origin_x_m=-2, origin_y_m=-5))
        grid.update_obstacle((0, 0), [(3, 1)], dynamic=False, label="cone", score=1.0)
        grid.update_litter([(2, -1)], label="leaf", score=0.9)
        grid.update_dynamic_prediction(
            [(4.0, 0.0, 0.3, 0.8)], track_id=2, label="person", velocity_xy_mps=(0, 1)
        )
        obstacle = grid.world_to_cell(3, 1)
        litter = grid.world_to_cell(2, -1)
        self.assertGreater(grid.probabilities()[obstacle], 0.5)
        self.assertGreater(grid.litter_score[litter], 0.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "map.png"
            grid.render(str(path))
            self.assertTrue(path.exists())

    def test_obstacle_contact_band_updates_each_cell_once(self):
        config = GridConfig(width_m=10, height_m=10, origin_x_m=-2, origin_y_m=-5)
        once = SemanticOccupancyGrid(config)
        repeated = SemanticOccupancyGrid(config)
        once.update_obstacle((0, 0), [(3, 1)], dynamic=False, label="cone", score=1.0)
        repeated.update_obstacle(
            (0, 0), [(3, 1), (3, 1), (3, 1)], dynamic=False, label="cone", score=1.0
        )
        np.testing.assert_allclose(once.static_log_odds, repeated.static_log_odds, atol=1e-7)

    def test_low_score_static_obstacle_blocks_after_detector_acceptance(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
            label="low_score_cone", score=0.20, timestamp_s=0.0,
        )
        center = grid.world_to_cell(4.0, 0.0)
        self.assertIsNotNone(center)
        probability = float(grid.probabilities(False)[center])
        self.assertAlmostEqual(probability, grid.config.occupied_probability, places=6)
        self.assertGreater(probability, 0.62)
        self.assertEqual(grid.observations[-1]["score"], 0.20)

    def test_low_score_dynamic_obstacle_blocks_after_detector_acceptance(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=True,
            label="low_score_person", score=0.20,
        )
        center = grid.world_to_cell(4.0, 0.0)
        self.assertIsNotNone(center)
        probability = float(grid.probabilities(True)[center])
        self.assertAlmostEqual(probability, grid.config.occupied_probability, places=6)
        self.assertGreater(probability, 0.62)

    def test_endpoint_only_obstacle_does_not_invent_free_ray(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        grid.update_obstacle_endpoints(
            [(4.0, 0.0)], dynamic=False, label="cone", score=0.4,
            timestamp_s=1.0,
        )
        endpoint = grid.world_to_cell(4.0, 0.0)
        between = grid.world_to_cell(2.0, 0.0)
        self.assertIsNotNone(endpoint)
        self.assertIsNotNone(between)
        self.assertGreater(float(grid.probabilities(False)[endpoint]), 0.62)
        self.assertEqual(float(grid.static_log_odds[between]), 0.0)
        self.assertEqual(grid.observations[-1]["free_space_updated"], False)
        self.assertEqual(grid.observations[-1]["kind"], "static_endpoint_only")

    def test_obstacle_score_must_be_a_finite_probability(self):
        grid = SemanticOccupancyGrid(GridConfig())
        for score in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(score=score):
                with self.assertRaisesRegex(
                    ValueError, "obstacle score must be finite and in \\[0, 1\\]"
                ):
                    grid.update_obstacle(
                        (0.0, 0.0), [(1.0, 0.0)], dynamic=False,
                        label="invalid", score=score,
                    )

    def test_wide_obstacle_contact_points_form_continuous_occupied_band(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=10.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-5.0,
        ))
        contacts = [(4.0, -2.0), (4.0, 0.0), (4.0, 2.0)]
        grid.update_obstacle(
            (1.0, 0.0), contacts, dynamic=False,
            label="wide_barrier", score=0.95, timestamp_s=0.0,
        )
        for y_m in np.linspace(-2.0, 2.0, 81):
            cell = grid.world_to_cell(4.0, float(y_m))
            self.assertIsNotNone(cell)
            self.assertGreater(float(grid.probabilities(False)[cell]), 0.62)
            self.assertEqual(int(grid.static_hits[cell]), 1)

    def test_single_static_obstacle_blocks_immediately_then_expires(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
            static_confirmation_hits=2,
            static_confirmation_window_s=1.0,
        ))
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
            label="cone", score=0.95, timestamp_s=0.0,
        )
        center = grid.world_to_cell(4.0, 0.0)
        self.assertEqual(int(grid.static_hits[center]), 1)
        self.assertGreater(float(grid.probabilities(False)[center]), 0.62)
        visible = np.ones_like(grid.static_hits, dtype=bool)
        self.assertEqual(grid.prune_unconfirmed_static(1.01, visible), 0)
        self.assertEqual(int(grid.static_visible_misses[center]), 1)
        self.assertEqual(grid.prune_unconfirmed_static(1.02, visible), 0)
        self.assertEqual(int(grid.static_visible_misses[center]), 2)
        self.assertEqual(grid.prune_unconfirmed_static(1.03, visible), 9)
        self.assertEqual(int(grid.static_hits[center]), 0)
        self.assertAlmostEqual(float(grid.probabilities(False)[center]), 0.5, places=6)

    def test_confirmed_static_obstacle_persists(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
            static_confirmation_hits=2,
            static_confirmation_window_s=1.0,
        ))
        for timestamp in (0.0, 0.5):
            grid.update_obstacle(
                (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
                label="bollard", score=0.95, timestamp_s=timestamp,
            )
        center = grid.world_to_cell(4.0, 0.0)
        self.assertEqual(int(grid.static_hits[center]), 2)
        visible = np.ones_like(grid.static_hits, dtype=bool)
        self.assertEqual(grid.prune_unconfirmed_static(100.0, visible), 0)
        self.assertGreater(float(grid.probabilities(False)[center]), 0.62)

    def test_confirmed_static_is_not_eroded_by_farther_visual_contact_rays(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        for timestamp in (0.0, 0.5):
            grid.update_obstacle(
                (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
                label="confirmed_cone", score=0.95, timestamp_s=timestamp,
            )
        confirmed = grid.world_to_cell(4.0, 0.0)
        before = float(grid.static_log_odds[confirmed])
        for index in range(10):
            grid.update_obstacle(
                (1.0, 0.0), [(7.0, 0.0)], dynamic=False,
                label="far_wall", score=1.0, timestamp_s=1.0 + index,
            )
        self.assertEqual(int(grid.static_hits[confirmed]), 2)
        self.assertAlmostEqual(float(grid.static_log_odds[confirmed]), before, places=7)
        self.assertGreater(float(grid.probabilities(False)[confirmed]), 0.62)

    def test_provisional_static_is_not_eroded_before_visible_miss_lifecycle(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
            label="provisional_cone", score=0.95, timestamp_s=0.0,
        )
        candidate = grid.world_to_cell(4.0, 0.0)
        before = float(grid.static_log_odds[candidate])
        grid.update_obstacle(
            (1.0, 0.0), [(7.0, 0.0)], dynamic=False,
            label="far_wall", score=1.0, timestamp_s=0.1,
        )
        self.assertEqual(int(grid.static_hits[candidate]), 1)
        self.assertAlmostEqual(float(grid.static_log_odds[candidate]), before, places=7)
        self.assertGreater(float(grid.probabilities(False)[candidate]), 0.62)

    def test_new_static_endpoint_overrides_accumulated_visual_free_prior(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        new_obstacle = grid.world_to_cell(4.0, 0.0)
        for index in range(10):
            grid.update_obstacle(
                (1.0, 0.0), [(7.0, 0.0)], dynamic=False,
                label="far_wall", score=1.0, timestamp_s=0.1 * index,
            )
        self.assertLessEqual(float(grid.static_log_odds[new_obstacle]), -4.9)
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
            label="new_cone", score=0.95, timestamp_s=1.1,
        )
        self.assertEqual(int(grid.static_hits[new_obstacle]), 1)
        self.assertGreater(float(grid.probabilities(False)[new_obstacle]), 0.62)

    def test_new_dynamic_endpoint_overrides_accumulated_dynamic_free_prior(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        new_person = grid.world_to_cell(4.0, 0.0)
        for _ in range(10):
            grid.update_obstacle(
                (1.0, 0.0), [(7.0, 0.0)], dynamic=True,
                label="far_person", score=1.0,
            )
        self.assertLessEqual(float(grid.dynamic_log_odds[new_person]), -4.9)
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=True,
            label="new_person", score=0.95,
        )
        self.assertGreater(float(grid.probabilities(True)[new_person]), 0.62)

    def test_unconfirmed_static_does_not_expire_outside_current_view(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
        ))
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
            label="cone", score=0.95, timestamp_s=0.0,
        )
        invisible = np.zeros_like(grid.static_hits, dtype=bool)
        self.assertEqual(grid.prune_unconfirmed_static(10.0, invisible), 0)
        center = grid.world_to_cell(4.0, 0.0)
        self.assertEqual(int(grid.static_hits[center]), 1)
        self.assertEqual(int(grid.static_visible_misses[center]), 0)
        self.assertGreater(float(grid.probabilities(False)[center]), 0.62)

    def test_static_prune_rejects_zero_visible_miss_threshold(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
            static_clear_visible_misses=0,
        ))
        visible = np.ones_like(grid.static_hits, dtype=bool)
        with self.assertRaisesRegex(
            ValueError, "static_clear_visible_misses must be at least one"
        ):
            grid.prune_unconfirmed_static(1.0, visible)

    def test_current_frame_static_detection_resets_visible_misses_before_prune(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
        ))
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
            label="cone", score=0.95, timestamp_s=0.0,
        )
        visible = np.ones_like(grid.static_hits, dtype=bool)
        grid.prune_unconfirmed_static(1.01, visible)
        grid.prune_unconfirmed_static(1.02, visible)
        center = grid.world_to_cell(4.0, 0.0)
        self.assertEqual(int(grid.static_visible_misses[center]), 2)
        grid.update_obstacle(
            (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
            label="cone", score=0.95, timestamp_s=1.03,
        )
        self.assertEqual(grid.prune_unconfirmed_static(1.03, visible), 0)
        self.assertEqual(int(grid.static_hits[center]), 1)
        self.assertEqual(int(grid.static_visible_misses[center]), 0)

    def test_foreground_obstacle_shadow_blocks_false_visible_misses(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10.0, height_m=6.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=-3.0,
        ))
        grid.update_obstacle(
            (1.0, 0.0), [(7.0, 0.0)], dynamic=False,
            label="far_cone", score=0.95, timestamp_s=0.0,
        )
        far_cell = grid.world_to_cell(7.0, 0.0)
        near_points = [(4.0, -0.5), (4.0, 0.0), (4.0, 0.5)]
        shadow = grid.obstacle_occlusion_shadow((1.0, 0.0), near_points)
        self.assertTrue(shadow[far_cell])
        self.assertFalse(shadow[grid.world_to_cell(2.0, 0.0)])

        visible = np.ones_like(grid.static_hits, dtype=bool) & ~shadow
        for timestamp in (1.1, 1.2, 1.3):
            self.assertEqual(grid.prune_unconfirmed_static(timestamp, visible), 0)
        self.assertEqual(int(grid.static_hits[far_cell]), 1)
        self.assertEqual(int(grid.static_visible_misses[far_cell]), 0)
        self.assertGreater(float(grid.probabilities(False)[far_cell]), 0.62)

        unoccluded = np.ones_like(grid.static_hits, dtype=bool)
        for timestamp in (2.1, 2.2):
            self.assertEqual(grid.prune_unconfirmed_static(timestamp, unoccluded), 0)
        self.assertGreater(grid.prune_unconfirmed_static(2.3, unoccluded), 0)
        self.assertEqual(int(grid.static_hits[far_cell]), 0)

    def test_same_frame_static_duplicate_does_not_confirm_or_reinforce_endpoint(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
        ))
        kwargs = dict(
            sensor_xy=(1.0, 0.0), obstacle_points_xy=[(4.0, 0.0)],
            dynamic=False, label="cone", score=0.95, timestamp_s=1.0,
        )
        grid.update_obstacle(**kwargs)
        center = grid.world_to_cell(4.0, 0.0)
        first_endpoint = float(grid.static_log_odds[center])
        grid.update_obstacle(**kwargs)
        self.assertEqual(int(grid.static_hits[center]), 1)
        self.assertAlmostEqual(float(grid.static_log_odds[center]), first_endpoint, places=7)

    def test_late_static_second_hit_restarts_confirmation(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=10, height_m=6, resolution_m=0.1,
            origin_x_m=0, origin_y_m=-3,
            static_confirmation_window_s=1.0,
        ))
        for timestamp in (0.0, 2.0):
            grid.update_obstacle(
                (1.0, 0.0), [(4.0, 0.0)], dynamic=False,
                label="cone", score=0.95, timestamp_s=timestamp,
            )
        center = grid.world_to_cell(4.0, 0.0)
        self.assertEqual(int(grid.static_hits[center]), 1)

    def test_dynamic_decay(self):
        grid = SemanticOccupancyGrid(GridConfig(width_m=10, height_m=10, origin_x_m=-2, origin_y_m=-5, dynamic_decay=0.5))
        grid.update_obstacle((0, 0), [(3, 0)], dynamic=True, label="person", score=1.0)
        before = grid.dynamic_log_odds.copy()
        grid.decay_dynamic()
        self.assertLess(abs(grid.dynamic_log_odds).max(), abs(before).max())

    def test_dynamic_decay_is_frame_rate_independent_when_timed(self):
        config = GridConfig(
            width_m=10, height_m=10, origin_x_m=-2, origin_y_m=-5,
            dynamic_half_life_s=1.0,
        )
        once = SemanticOccupancyGrid(config)
        stepped = SemanticOccupancyGrid(config)
        for grid in (once, stepped):
            grid.update_obstacle((0, 0), [(3, 0)], dynamic=True, label="person", score=1.0)
        once.decay_dynamic(1.0)
        for _ in range(10):
            stepped.decay_dynamic(0.1)
        np.testing.assert_allclose(once.dynamic_log_odds, stepped.dynamic_log_odds, atol=1e-6)

    def test_dynamic_prediction_marks_corridor_without_free_space_rays(self):
        grid = SemanticOccupancyGrid(
            GridConfig(width_m=10, height_m=8, resolution_m=0.1, origin_x_m=0, origin_y_m=-4)
        )
        occupied = grid.update_dynamic_prediction(
            [(4.0, -1.0, 0.30, 0.9), (4.0, 0.0, 0.40, 0.7)],
            track_id=3,
            label="person",
            velocity_xy_mps=(0.0, 1.0),
        )
        self.assertGreater(occupied, 0)
        crossing = grid.world_to_cell(4.0, 0.0)
        before_object = grid.world_to_cell(2.0, 0.0)
        self.assertGreater(float(grid.probabilities(True)[crossing]), 0.62)
        self.assertAlmostEqual(float(grid.dynamic_prediction_log_odds[before_object]), 0.0, places=7)
        self.assertEqual(grid.observations[-1]["kind"], "dynamic_prediction")

    def test_overlapping_prediction_disks_from_one_track_fuse_once(self):
        config = GridConfig(width_m=5, height_m=5, resolution_m=0.1, origin_x_m=0, origin_y_m=-2.5)
        one = SemanticOccupancyGrid(config)
        repeated = SemanticOccupancyGrid(config)
        one.update_dynamic_prediction(
            [(2.0, 0.0, 0.5, 0.8)], track_id=1, label="person", velocity_xy_mps=(0, 0)
        )
        repeated.update_dynamic_prediction(
            [(2.0, 0.0, 0.5, 0.8), (2.0, 0.0, 0.5, 0.8)],
            track_id=1, label="person", velocity_xy_mps=(0, 0),
        )
        np.testing.assert_allclose(
            one.dynamic_prediction_log_odds,
            repeated.dynamic_prediction_log_odds,
            atol=1e-7,
        )

    def test_replacing_same_forecast_does_not_saturate_across_frames(self):
        grid = SemanticOccupancyGrid(
            GridConfig(width_m=5, height_m=5, resolution_m=0.1, origin_x_m=0, origin_y_m=-2.5)
        )
        points = [(2.0, 0.0, 0.5, 0.8)]
        grid.update_dynamic_prediction(points, track_id=1, label="person", velocity_xy_mps=(0, 0))
        first = grid.dynamic_prediction_log_odds.copy()
        grid.clear_dynamic_predictions()
        grid.update_dynamic_prediction(points, track_id=1, label="person", velocity_xy_mps=(0, 0))
        np.testing.assert_allclose(grid.dynamic_prediction_log_odds, first, atol=1e-7)

    def test_prediction_layer_is_replaceable_without_erasing_observed_dynamic_evidence(self):
        grid = SemanticOccupancyGrid(
            GridConfig(width_m=6, height_m=6, resolution_m=0.1, origin_x_m=0, origin_y_m=-3)
        )
        grid.update_obstacle((1.0, 0.0), [(2.0, 0.0)], dynamic=True, label="person", score=0.9)
        observed = grid.dynamic_log_odds.copy()
        grid.update_dynamic_prediction(
            [(4.0, 0.0, 0.4, 0.8)], track_id=1, label="person", velocity_xy_mps=(1, 0)
        )
        self.assertGreater(np.count_nonzero(grid.dynamic_prediction_log_odds), 0)
        observed_free = grid.world_to_cell(1.5, 0.0)
        self.assertLess(float(grid.probabilities(True)[observed_free]), 0.5)
        cleared = grid.clear_dynamic_predictions()
        self.assertGreater(cleared, 0)
        self.assertEqual(np.count_nonzero(grid.dynamic_prediction_log_odds), 0)
        np.testing.assert_allclose(grid.dynamic_log_odds, observed)

    def test_contact_band_counts_once_per_detection(self):
        grid = SemanticOccupancyGrid(
            GridConfig(width_m=4, height_m=4, resolution_m=0.1, origin_x_m=-2, origin_y_m=-2)
        )
        repeated_contact_points = [(0.0, 0.0)] * 20
        grid.update_litter(repeated_contact_points, label="litter", score=0.8)
        center = grid.world_to_cell(0.0, 0.0)
        self.assertIsNotNone(center)
        self.assertEqual(int(grid.litter_hits[center]), 1)
        self.assertAlmostEqual(float(grid.litter_score[center]), 0.8, places=6)
        grid.update_litter(repeated_contact_points, label="litter", score=0.8)
        self.assertEqual(int(grid.litter_hits[center]), 2)
        self.assertAlmostEqual(float(grid.litter_score[center]), 1.6, places=6)

    def test_unconfirmed_litter_expires_after_confirmation_window(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
            litter_confirmation_hits=2,
            litter_confirmation_window_s=1.0,
        ))
        grid.update_litter([(0.0, 0.0)], label="litter", score=0.8, timestamp_s=2.0)
        center = grid.world_to_cell(0.0, 0.0)
        self.assertEqual(int(grid.litter_hits[center]), 1)
        cleared = grid.prune_unconfirmed_litter(3.01)
        self.assertEqual(cleared, 9)
        self.assertEqual(int(grid.litter_hits[center]), 0)
        self.assertEqual(float(grid.litter_score[center]), 0.0)
        self.assertTrue(np.isnan(grid.litter_last_seen_s[center]))
        self.assertEqual(grid.observations[-1]["kind"], "litter_unconfirmed_expired")

    def test_confirmed_litter_persists_until_clean_ack(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
            litter_confirmation_hits=2,
            litter_confirmation_window_s=1.0,
        ))
        for timestamp in (2.0, 2.5):
            grid.update_litter(
                [(0.0, 0.0)], label="leaf", score=0.8, timestamp_s=timestamp
            )
        center = grid.world_to_cell(0.0, 0.0)
        self.assertEqual(int(grid.litter_hits[center]), 2)
        self.assertEqual(grid.prune_unconfirmed_litter(100.0), 0)
        self.assertGreater(float(grid.litter_score[center]), 0.0)
        grid.mark_litter_cleaned((0.0, 0.0), 0.2)
        self.assertEqual(int(grid.litter_hits[center]), 0)
        self.assertTrue(np.isnan(grid.litter_last_seen_s[center]))

    def test_clean_ack_clears_only_evidence_present_at_plan_revision(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=0.0,
            litter_confirmation_radius_m=0.0,
        ))
        grid.update_litter([(2.0, 2.0)], label="litter", score=0.8, timestamp_s=0.0)
        plan_revision = grid.revision
        grid.update_litter([(2.35, 2.0)], label="litter", score=0.9, timestamp_s=0.1)
        cleared = grid.mark_litter_cleaned(
            (2.0, 2.0),
            0.5,
            maximum_source_revision=plan_revision,
            commit_id="plan:command:1",
        )
        self.assertGreater(cleared, 0)
        newer = grid.world_to_cell(2.35, 2.0)
        assert newer is not None
        self.assertGreater(grid.litter_score[newer], 0.0)
        self.assertGreater(grid.litter_revision[newer], plan_revision)
        with self.assertRaisesRegex(ValueError, "already committed"):
            grid.mark_litter_cleaned(
                (2.0, 2.0),
                0.5,
                maximum_source_revision=plan_revision,
                commit_id="plan:command:1",
            )

    def test_clean_ack_uses_physical_radius_not_ceiled_cell_radius(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=3.0,
            height_m=3.0,
            resolution_m=0.1,
            origin_x_m=0.0,
            origin_y_m=0.0,
        ))
        center = (10, 10)
        adjacent = (10, 11)
        grid.litter_score[center] = 1.0
        grid.litter_hits[center] = 1
        grid.litter_score[adjacent] = 1.0
        grid.litter_hits[adjacent] = 1

        cleared = grid.mark_litter_cleaned(
            grid.cell_to_world(*center),
            0.01,
        )

        self.assertEqual(cleared, 1)
        self.assertEqual(float(grid.litter_score[center]), 0.0)
        self.assertGreater(float(grid.litter_score[adjacent]), 0.0)

    def test_litter_revision_and_cleaning_commit_survive_save_load(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=2.0, height_m=2.0, resolution_m=0.1,
            origin_x_m=0.0, origin_y_m=0.0,
        ))
        grid.update_litter([(1.0, 1.0)], label="leaf", score=0.9)
        source_revision = grid.revision
        grid.mark_litter_cleaned(
            (1.0, 1.0), 0.2,
            maximum_source_revision=source_revision,
            commit_id="commit-1",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.npz"
            grid.save(str(path))
            restored = SemanticOccupancyGrid.load(str(path))
        self.assertIn("commit-1", restored.cleaning_commit_ids)
        self.assertEqual(restored.lineage_id, grid.lineage_id)
        np.testing.assert_array_equal(restored.litter_revision, grid.litter_revision)

    def test_late_second_litter_hit_restarts_confirmation(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
            litter_confirmation_hits=2,
            litter_confirmation_window_s=1.0,
        ))
        grid.update_litter([(0.0, 0.0)], label="litter", score=0.8, timestamp_s=0.0)
        grid.update_litter([(0.0, 0.0)], label="litter", score=0.9, timestamp_s=2.0)
        center = grid.world_to_cell(0.0, 0.0)
        self.assertEqual(int(grid.litter_hits[center]), 1)
        self.assertAlmostEqual(float(grid.litter_score[center]), 0.9, places=6)
        self.assertEqual(float(grid.litter_last_seen_s[center]), 2.0)

    def test_litter_timestamp_cannot_move_backwards(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
        ))
        grid.update_litter([(0.0, 0.0)], label="litter", score=0.8, timestamp_s=2.0)
        with self.assertRaisesRegex(ValueError, "backwards"):
            grid.update_litter(
                [(0.0, 0.0)], label="litter", score=0.8, timestamp_s=1.9
            )

    def test_duplicate_detections_in_same_frame_count_as_one_hit(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
        ))
        grid.update_litter(
            [(0.0, 0.0)], label="litter", score=0.6, timestamp_s=1.0
        )
        grid.update_litter(
            [(0.0, 0.0)], label="leaf", score=0.9, timestamp_s=1.0
        )
        center = grid.world_to_cell(0.0, 0.0)
        self.assertEqual(int(grid.litter_hits[center]), 1)
        self.assertAlmostEqual(float(grid.litter_score[center]), 0.9, places=6)

    def test_nearby_cross_frame_jitter_associates_and_confirms(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
            litter_confirmation_radius_m=0.30,
        ))
        grid.update_litter(
            [(0.0, 0.0)], label="litter", score=0.8, timestamp_s=1.0
        )
        grid.update_litter(
            [(0.35, 0.0)], label="litter", score=0.9, timestamp_s=1.2
        )
        latest = grid.world_to_cell(0.35, 0.0)
        self.assertEqual(int(grid.litter_hits[latest]), 2)
        self.assertGreaterEqual(float(grid.litter_score[latest]), 1.7 - 1e-6)
        self.assertEqual(grid.prune_unconfirmed_litter(10.0), 0)

    def test_same_frame_jitter_does_not_associate_as_temporal_confirmation(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
            litter_confirmation_radius_m=0.30,
        ))
        grid.update_litter(
            [(0.0, 0.0)], label="litter", score=0.8, timestamp_s=1.0
        )
        grid.update_litter(
            [(0.35, 0.0)], label="litter", score=0.9, timestamp_s=1.0
        )
        self.assertEqual(int(grid.litter_hits.max()), 1)

    def test_jitter_outside_association_radius_remains_unconfirmed(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4, height_m=4, resolution_m=0.1,
            origin_x_m=-2, origin_y_m=-2,
            litter_confirmation_radius_m=0.20,
        ))
        grid.update_litter(
            [(0.0, 0.0)], label="litter", score=0.8, timestamp_s=1.0
        )
        grid.update_litter(
            [(0.70, 0.0)], label="litter", score=0.9, timestamp_s=1.2
        )
        self.assertEqual(int(grid.litter_hits.max()), 1)

    def test_repeated_component_does_not_lend_confirmation_to_remote_new_litter(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=6.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=-1.0, origin_y_m=-2.0,
            litter_confirmation_hits=2,
            litter_confirmation_window_s=1.0,
            litter_confirmation_radius_m=0.30,
        ))
        grid.update_litter(
            [(0.0, 0.0)], label="litter", score=0.8, timestamp_s=1.0,
        )
        grid.update_litter(
            [(0.10, 0.0), (2.0, 0.0)],
            label="litter", score=0.9, timestamp_s=1.2,
        )
        repeated = grid.world_to_cell(0.10, 0.0)
        remote_new = grid.world_to_cell(2.0, 0.0)
        self.assertEqual(int(grid.litter_hits[repeated]), 2)
        self.assertEqual(int(grid.litter_hits[remote_new]), 1)
        self.assertGreaterEqual(float(grid.litter_score[repeated]), 1.7)
        self.assertAlmostEqual(float(grid.litter_score[remote_new]), 0.9, places=6)

    def test_one_previous_component_cannot_clone_into_two_current_components(self):
        grid = SemanticOccupancyGrid(GridConfig(
            width_m=4.0, height_m=4.0, resolution_m=0.1,
            origin_x_m=-2.0, origin_y_m=-2.0,
            litter_confirmation_hits=2,
            litter_confirmation_window_s=1.0,
            litter_confirmation_radius_m=0.30,
        ))
        grid.update_litter(
            [(0.0, 0.0)], label="litter", score=0.8, timestamp_s=1.0,
        )
        grid.update_litter(
            [(-0.25, 0.0), (0.25, 0.0)],
            label="litter", score=0.9, timestamp_s=1.2,
        )
        split_hits = sorted(int(grid.litter_hits[grid.world_to_cell(x, 0.0)]) for x in (-0.25, 0.25))
        self.assertEqual(split_hits, [1, 2])

    def test_save_and_load_round_trip(self):
        grid = SemanticOccupancyGrid(GridConfig(width_m=10, height_m=10, origin_x_m=-2, origin_y_m=-5))
        grid.update_obstacle(
            (0, 0), [(3, 1)], dynamic=False, label="cone", score=1.0,
            timestamp_s=1.0,
        )
        grid.update_litter([(2, -1)], label="leaf", score=0.9, timestamp_s=1.25)
        grid.update_dynamic_prediction(
            [(4.0, 0.0, 0.3, 0.8)], track_id=2, label="person", velocity_xy_mps=(0, 1)
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "grid.npz"
            grid.save(str(path))
            restored = SemanticOccupancyGrid.load(str(path))
        self.assertEqual(restored.config, grid.config)
        self.assertEqual(restored.observations, grid.observations)
        self.assertTrue((restored.static_log_odds == grid.static_log_odds).all())
        self.assertTrue((restored.static_hits == grid.static_hits).all())
        self.assertTrue((restored.static_visible_misses == grid.static_visible_misses).all())
        np.testing.assert_allclose(
            restored.static_last_seen_s, grid.static_last_seen_s, equal_nan=True
        )
        np.testing.assert_allclose(
            restored.static_last_miss_s, grid.static_last_miss_s, equal_nan=True
        )
        self.assertTrue((restored.dynamic_prediction_log_odds == grid.dynamic_prediction_log_odds).all())
        self.assertTrue((restored.litter_score == grid.litter_score).all())
        self.assertTrue((restored.litter_hits == grid.litter_hits).all())
        self.assertTrue((restored.observed_mask == grid.observed_mask).all())
        self.assertEqual(restored.coverage_revision, grid.coverage_revision)
        np.testing.assert_allclose(
            restored.litter_last_seen_s, grid.litter_last_seen_s, equal_nan=True
        )
        self.assertEqual(restored.revision, grid.revision)

    def test_loads_legacy_map_without_litter_timestamp_layer(self):
        config = {
            "width_m": 2.0,
            "height_m": 2.0,
            "resolution_m": 0.1,
            "origin_x_m": 0.0,
            "origin_y_m": 0.0,
            "occupied_probability": 0.72,
            "free_probability": 0.35,
            "dynamic_decay": 0.82,
            "dynamic_half_life_s": 1.0,
        }
        shape = (20, 20)
        litter_score = np.zeros(shape, dtype=np.float32)
        litter_score[10, 10] = 0.9
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy_grid.npz"
            np.savez_compressed(
                path,
                static_log_odds=np.zeros(shape, dtype=np.float32),
                dynamic_log_odds=np.zeros(shape, dtype=np.float32),
                litter_score=litter_score,
                config=np.asarray(json.dumps(config)),
                observations=np.asarray("[]"),
                revision=np.asarray(3, dtype=np.int64),
            )
            restored = SemanticOccupancyGrid.load(str(path))
        self.assertEqual(restored.config.litter_confirmation_hits, 2)
        self.assertEqual(restored.config.static_confirmation_hits, 2)
        self.assertEqual(int(restored.static_hits.max()), 0)
        self.assertEqual(int(restored.static_visible_misses.max()), 0)
        self.assertTrue(np.isnan(restored.static_last_seen_s).all())
        self.assertTrue(np.isnan(restored.static_last_miss_s).all())
        self.assertEqual(int(restored.litter_hits[10, 10]), 1)
        self.assertTrue(np.isnan(restored.litter_last_seen_s).all())
        self.assertEqual(restored.revision, 3)


if __name__ == "__main__":
    unittest.main()
