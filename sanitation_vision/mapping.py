from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Iterable
import uuid

import numpy as np
from PIL import Image, ImageDraw

from .geometry import Pose2D


def _logit(probability: float) -> float:
    p = min(max(probability, 1e-5), 1.0 - 1e-5)
    return math.log(p / (1.0 - p))


def _mask_components(mask: np.ndarray) -> list[np.ndarray]:
    """Return deterministic 8-connected coordinate arrays for a sparse mask."""
    remaining = {tuple(int(value) for value in cell) for cell in np.argwhere(mask)}
    components: list[np.ndarray] = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        stack = [seed]
        cells = [seed]
        while stack:
            row, col = stack.pop()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    neighbor = (row + dr, col + dc)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
                        cells.append(neighbor)
        components.append(np.asarray(sorted(cells), dtype=np.int32))
    return components


@dataclass(frozen=True)
class GridConfig:
    width_m: float = 40.0
    height_m: float = 40.0
    resolution_m: float = 0.10
    origin_x_m: float = -10.0
    origin_y_m: float = -20.0
    occupied_probability: float = 0.72
    free_probability: float = 0.35
    dynamic_decay: float = 0.82
    dynamic_half_life_s: float = 1.0
    static_confirmation_hits: int = 2
    static_confirmation_window_s: float = 1.0
    static_clear_visible_misses: int = 3
    litter_confirmation_hits: int = 2
    litter_confirmation_window_s: float = 1.0
    litter_confirmation_radius_m: float = 0.30
    candidate_litter_ttl_s: float = 5.0


class SemanticOccupancyGrid:
    """Static/dynamic obstacles plus isolated candidate and sweepable litter layers."""

    def __init__(self, config: GridConfig | None = None):
        self.config = config or GridConfig()
        self.cols = int(math.ceil(self.config.width_m / self.config.resolution_m))
        self.rows = int(math.ceil(self.config.height_m / self.config.resolution_m))
        shape = (self.rows, self.cols)
        self.static_log_odds = np.zeros(shape, dtype=np.float32)
        self.static_hits = np.zeros(shape, dtype=np.uint16)
        self.static_last_seen_s = np.full(shape, np.nan, dtype=np.float64)
        self.static_visible_misses = np.zeros(shape, dtype=np.uint16)
        self.static_last_miss_s = np.full(shape, np.nan, dtype=np.float64)
        self.dynamic_log_odds = np.zeros(shape, dtype=np.float32)
        self.dynamic_prediction_log_odds = np.zeros(shape, dtype=np.float32)
        self.litter_score = np.zeros(shape, dtype=np.float32)
        self.litter_hits = np.zeros(shape, dtype=np.uint16)
        self.litter_last_seen_s = np.full(shape, np.nan, dtype=np.float64)
        self.litter_revision = np.zeros(shape, dtype=np.int64)
        self.candidate_litter_score = np.zeros(shape, dtype=np.float32)
        self.candidate_litter_hits = np.zeros(shape, dtype=np.uint16)
        self.candidate_litter_last_seen_s = np.full(shape, np.nan, dtype=np.float64)
        self.observed_mask = np.zeros(shape, dtype=bool)
        self.coverage_revision = 0
        self.cleaning_commit_ids: set[str] = set()
        self.observations: list[dict] = []
        self.revision = 0
        self.lineage_id = uuid.uuid4().hex

    def _touch(self) -> None:
        self.revision += 1

    def record_observed_mask(self, observed_mask: np.ndarray) -> int:
        """Accumulate genuinely visible cells without invalidating motion plans.

        Coverage changes have their own revision because newly observed free
        space affects map-area accounting but not obstacle/litter plan content.
        """
        observed = np.asarray(observed_mask, dtype=bool)
        expected = (self.rows, self.cols)
        if observed.shape != expected:
            raise ValueError(f"observed_mask has shape {observed.shape}, expected {expected}")
        newly_observed = observed & ~self.observed_mask
        count = int(np.count_nonzero(newly_observed))
        if count:
            self.observed_mask |= observed
            self.coverage_revision += 1
        return count

    def world_to_cell(self, x_m: float, y_m: float) -> tuple[int, int] | None:
        col = int(math.floor((x_m - self.config.origin_x_m) / self.config.resolution_m))
        row_from_bottom = int(math.floor((y_m - self.config.origin_y_m) / self.config.resolution_m))
        row = self.rows - 1 - row_from_bottom
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return row, col
        return None

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        x = self.config.origin_x_m + (col + 0.5) * self.config.resolution_m
        y = self.config.origin_y_m + (self.rows - row - 0.5) * self.config.resolution_m
        return x, y

    @staticmethod
    def _bresenham(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
        y0, x0 = start
        y1, x1 = end
        dx, sx = abs(x1 - x0), 1 if x0 < x1 else -1
        dy, sy = -abs(y1 - y0), 1 if y0 < y1 else -1
        err = dx + dy
        cells = []
        while True:
            cells.append((y0, x0))
            if x0 == x1 and y0 == y1:
                return cells
            twice = 2 * err
            if twice >= dy:
                err += dy
                x0 += sx
            if twice <= dx:
                err += dx
                y0 += sy

    def decay_dynamic(self, elapsed_s: float | None = None) -> None:
        """Decay dynamic evidence consistently across variable frame rates.

        Calls without elapsed time retain the original per-update behavior for
        compatibility. Runtime sequence processing supplies elapsed seconds and
        therefore uses the configured physical half-life.
        """
        if elapsed_s is None:
            factor = self.config.dynamic_decay
        else:
            if elapsed_s < 0.0:
                raise ValueError("elapsed_s must be non-negative")
            if self.config.dynamic_half_life_s <= 0.0:
                raise ValueError("dynamic_half_life_s must be positive")
            factor = 0.5 ** (elapsed_s / self.config.dynamic_half_life_s)
        self.dynamic_log_odds *= factor
        self.dynamic_log_odds[np.abs(self.dynamic_log_odds) < 0.03] = 0.0
        self._touch()

    @staticmethod
    def _increment_hits(region: np.ndarray) -> None:
        maximum = np.iinfo(np.uint16).max
        region[...] = np.minimum(region.astype(np.uint32) + 1, maximum).astype(np.uint16)

    def _prepare_static_observation(
        self, occupied: np.ndarray, timestamp_s: float
    ) -> np.ndarray:
        """Return cells eligible for one new static-obstacle frame hit."""
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("static obstacle timestamp_s must be nonnegative and finite")
        if self.config.static_confirmation_hits < 1:
            raise ValueError("static_confirmation_hits must be at least one")
        if self.config.static_confirmation_window_s <= 0.0:
            raise ValueError("static_confirmation_window_s must be positive")
        if self.config.static_clear_visible_misses < 1:
            raise ValueError("static_clear_visible_misses must be at least one")
        finite = np.isfinite(self.static_last_seen_s)
        if np.any(finite & (timestamp < self.static_last_seen_s)):
            raise ValueError("static obstacle timestamps must not move backwards")
        stale = (
            occupied
            & finite
            & ((timestamp - self.static_last_seen_s) > self.config.static_confirmation_window_s)
            & (self.static_hits < self.config.static_confirmation_hits)
        )
        if stale.any():
            self.static_log_odds[stale] = 0.0
            self.static_hits[stale] = 0
            self.static_last_seen_s[stale] = np.nan
            self.static_visible_misses[stale] = 0
            self.static_last_miss_s[stale] = np.nan
        previous = self.static_last_seen_s[occupied].copy()
        new_temporal_hit = occupied.copy()
        new_temporal_hit[occupied] = ~np.isfinite(previous) | (timestamp > previous)
        self.static_last_seen_s[occupied] = timestamp
        self.static_visible_misses[occupied] = 0
        self.static_last_miss_s[occupied] = np.nan
        self.static_hits[new_temporal_hit] = np.minimum(
            self.static_hits[new_temporal_hit].astype(np.uint32) + 1,
            np.iinfo(np.uint16).max,
        ).astype(np.uint16)
        return new_temporal_hit

    def prune_unconfirmed_static(
        self, timestamp_s: float, visible_mask: np.ndarray
    ) -> int:
        """Expire provisional static cells only when freshly visible again."""
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("static obstacle timestamp_s must be nonnegative and finite")
        if self.config.static_confirmation_hits < 1:
            raise ValueError("static_confirmation_hits must be at least one")
        if self.config.static_confirmation_window_s <= 0.0:
            raise ValueError("static_confirmation_window_s must be positive")
        if self.config.static_clear_visible_misses < 1:
            raise ValueError("static_clear_visible_misses must be at least one")
        visible = np.asarray(visible_mask, dtype=bool)
        if visible.shape != (self.rows, self.cols):
            raise ValueError(
                f"visible_mask has shape {visible.shape}, expected {(self.rows, self.cols)}"
            )
        finite = np.isfinite(self.static_last_seen_s)
        if np.any(finite & (self.static_last_seen_s > timestamp)):
            raise ValueError("static obstacle prune timestamp precedes existing evidence")
        self.record_observed_mask(visible)
        candidate = (
            finite
            & ((timestamp - self.static_last_seen_s) > self.config.static_confirmation_window_s)
            & (self.static_hits > 0)
            & (self.static_hits < self.config.static_confirmation_hits)
            & visible
        )
        eligible_miss = candidate & (
            ~np.isfinite(self.static_last_miss_s)
            | (timestamp > self.static_last_miss_s)
        )
        self.static_visible_misses[eligible_miss] = np.minimum(
            self.static_visible_misses[eligible_miss].astype(np.uint32) + 1,
            np.iinfo(np.uint16).max,
        ).astype(np.uint16)
        self.static_last_miss_s[eligible_miss] = timestamp
        expired = candidate & (
            self.static_visible_misses >= self.config.static_clear_visible_misses
        )
        count = int(np.count_nonzero(expired))
        if count:
            self.static_log_odds[expired] = 0.0
            self.static_hits[expired] = 0
            self.static_last_seen_s[expired] = np.nan
            self.static_visible_misses[expired] = 0
            self.static_last_miss_s[expired] = np.nan
            self._touch()
            self.observations.append({
                "kind": "static_unconfirmed_expired",
                "timestamp_s": timestamp,
                "cleared_cells": count,
            })
        return count

    def world_polygon_mask(
        self, points_xy: Iterable[tuple[float, float]]
    ) -> np.ndarray:
        """Rasterize a map-frame polygon without mutating any grid layer."""
        cells = [self.world_to_cell(float(x), float(y)) for x, y in points_xy]
        cells = [cell for cell in cells if cell is not None]
        if len(cells) < 3:
            return np.zeros((self.rows, self.cols), dtype=bool)
        image = Image.new("1", (self.cols, self.rows), 0)
        ImageDraw.Draw(image).polygon([(col, row) for row, col in cells], fill=1)
        # ``np.asarray(PIL.Image)`` may expose a read-only view. Callers apply
        # conservative visibility exclusions in place, so return owned memory.
        return np.array(image, dtype=bool, copy=True)

    def obstacle_occlusion_shadow(
        self,
        sensor_xy: tuple[float, float],
        obstacle_points_xy: Iterable[tuple[float, float]],
    ) -> np.ndarray:
        """Rasterize ground cells hidden behind one opaque obstacle contact band.

        A camera frustum only proves that a ground cell is geometrically in
        view; it does not prove visibility through a foreground person, car or
        static object.  The contact points are ordered left/centre/right by the
        detector.  Their rays are extended to the map boundary and the region
        between the outer rays is withheld from negative-observation clearing.
        This method never changes occupancy probabilities.
        """
        shadow = np.zeros((self.rows, self.cols), dtype=bool)
        sensor = (float(sensor_xy[0]), float(sensor_xy[1]))
        if not all(math.isfinite(value) for value in sensor):
            raise ValueError("occlusion sensor coordinates must be finite")
        sensor_cell = self.world_to_cell(*sensor)
        if sensor_cell is None:
            return shadow

        epsilon = max(1e-6, self.config.resolution_m * 1e-3)
        x_min = self.config.origin_x_m + epsilon
        x_max = self.config.origin_x_m + self.cols * self.config.resolution_m - epsilon
        y_min = self.config.origin_y_m + epsilon
        y_max = self.config.origin_y_m + self.rows * self.config.resolution_m - epsilon

        contacts: list[tuple[float, float]] = []
        far_points: list[tuple[float, float]] = []
        for raw_point in obstacle_points_xy:
            point = (float(raw_point[0]), float(raw_point[1]))
            if not all(math.isfinite(value) for value in point):
                raise ValueError("occlusion obstacle coordinates must be finite")
            endpoint = self.world_to_cell(*point)
            if endpoint is None:
                continue
            dx, dy = point[0] - sensor[0], point[1] - sensor[1]
            distance = math.hypot(dx, dy)
            if distance <= 1e-9:
                continue
            ux, uy = dx / distance, dy / distance
            limits = []
            if ux > 1e-12:
                limits.append((x_max - sensor[0]) / ux)
            elif ux < -1e-12:
                limits.append((x_min - sensor[0]) / ux)
            if uy > 1e-12:
                limits.append((y_max - sensor[1]) / uy)
            elif uy < -1e-12:
                limits.append((y_min - sensor[1]) / uy)
            limits = [value for value in limits if value >= distance - 1e-9]
            if not limits:
                continue
            far_distance = min(limits)
            far = (sensor[0] + ux * far_distance, sensor[1] + uy * far_distance)
            far_cell = self.world_to_cell(*far)
            if far_cell is None:
                continue
            contacts.append(point)
            far_points.append(far)
            # Preserve even a one-pixel-wide occluder as a conservative ray.
            for row, col in self._bresenham(endpoint, far_cell):
                shadow[row, col] = True

        if len(contacts) >= 2:
            band = self.world_polygon_mask(
                [contacts[0], far_points[0], far_points[-1], contacts[-1]]
            )
            shadow |= band
        return shadow

    def update_obstacle(
        self,
        sensor_xy: tuple[float, float],
        obstacle_points_xy: Iterable[tuple[float, float]],
        *,
        dynamic: bool,
        label: str,
        score: float,
        timestamp_s: float | None = None,
    ) -> None:
        confidence = float(score)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("obstacle score must be finite and in [0, 1]")
        sensor = self.world_to_cell(*sensor_xy)
        if sensor is None:
            return
        layer = self.dynamic_log_odds if dynamic else self.static_log_odds
        # The detector/class threshold is the acceptance gate. Once a contact
        # has passed that gate it must reach the planner's occupied threshold
        # in one observation; multiplying endpoint evidence by a low accepted
        # score can otherwise create a visible-but-nonblocking obstacle.
        # Confidence still weakens monocular free-ray evidence because that
        # evidence is indirect and must not aggressively erase prior geometry.
        occupied_delta = _logit(self.config.occupied_probability)
        free_delta = _logit(self.config.free_probability) * confidence
        accepted = []
        endpoint_cells: list[tuple[int, int]] = []
        free_cells = np.zeros((self.rows, self.cols), dtype=bool)
        occupied_cells = np.zeros((self.rows, self.cols), dtype=bool)
        for point in obstacle_points_xy:
            endpoint = self.world_to_cell(*point)
            if endpoint is None:
                continue
            ray = self._bresenham(sensor, endpoint)
            for row, col in ray[:-1]:
                free_cells[row, col] = True
            row, col = ray[-1]
            occupied_cells[
                max(0, row - 1) : min(self.rows, row + 2),
                max(0, col - 1) : min(self.cols, col + 2),
            ] = True
            endpoint_cells.append(endpoint)
            accepted.append([float(point[0]), float(point[1])])
        # The bottom edge of one detected obstacle is a continuous contact
        # band, not three unrelated point obstacles.  Fill between ordered
        # left/centre/right contacts so a planner cannot pass through gaps in
        # a wide car, barrier or wall.  Keep the same one-cell endpoint guard.
        for first, second in zip(endpoint_cells, endpoint_cells[1:]):
            for row, col in self._bresenham(first, second):
                occupied_cells[
                    max(0, row - 1) : min(self.rows, row + 2),
                    max(0, col - 1) : min(self.cols, col + 2),
                ] = True
        # The three projected bottom-edge points belong to one detection.
        # Fuse their union once per cell so overlapping rays and endpoint
        # footprints do not multiply one frame's evidence.
        free_cells &= ~occupied_cells
        if accepted:
            self.record_observed_mask(free_cells | occupied_cells)
        if not dynamic and timestamp_s is not None:
            # A farther monocular contact projection is not sufficiently
            # strong evidence to erase an existing static obstacle candidate.
            # Provisional cells use the explicit visible-miss lifecycle below;
            # confirmed cells remain conservative until a qualified external
            # free-space source or an explicit map reset is introduced.
            free_cells &= self.static_hits == 0
        layer[free_cells] += free_delta
        if dynamic or timestamp_s is None:
            # A newly appeared person/cone must block immediately even if this
            # cell accumulated many earlier free-space rays.  Negative history
            # describes the old scene and must not cancel current occupied
            # evidence at the detected endpoint.
            layer[occupied_cells] = np.maximum(layer[occupied_cells], 0.0)
            layer[occupied_cells] += occupied_delta
        else:
            new_temporal_hit = self._prepare_static_observation(occupied_cells, timestamp_s)
            layer[new_temporal_hit] = np.maximum(layer[new_temporal_hit], 0.0)
            layer[new_temporal_hit] += occupied_delta
        np.clip(layer, -5.0, 5.0, out=layer)
        if accepted:
            self._touch()
            observation = {
                "kind": "dynamic" if dynamic else "static",
                "label": label,
                "score": confidence,
                "points": accepted,
            }
            if timestamp_s is not None:
                observation["timestamp_s"] = float(timestamp_s)
            self.observations.append(observation)

    def update_obstacle_endpoints(
        self,
        obstacle_points_xy: Iterable[tuple[float, float]],
        *,
        dynamic: bool,
        label: str,
        score: float,
        timestamp_s: float | None = None,
    ) -> None:
        """Fuse map-frame obstacle contacts without inventing free-space rays.

        This is the correct boundary for a producer that has already localized
        an object into ``map`` but has not supplied a synchronized sensor
        origin or a qualified visible-ground mask.  It marks only a guarded
        endpoint footprint.  Unlike :meth:`update_obstacle`, it never clears
        or weakens cells between the vehicle and the contact.
        """
        confidence = float(score)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("obstacle score must be finite and in [0, 1]")
        occupied = np.zeros((self.rows, self.cols), dtype=bool)
        accepted: list[list[float]] = []
        for raw_x, raw_y in obstacle_points_xy:
            point = (float(raw_x), float(raw_y))
            if not all(math.isfinite(value) for value in point):
                raise ValueError("obstacle endpoint coordinates must be finite")
            cell = self.world_to_cell(*point)
            if cell is None:
                continue
            row, col = cell
            occupied[
                max(0, row - 1) : min(self.rows, row + 2),
                max(0, col - 1) : min(self.cols, col + 2),
            ] = True
            accepted.append([point[0], point[1]])
        if not accepted:
            return
        occupied_delta = _logit(self.config.occupied_probability)
        layer = self.dynamic_log_odds if dynamic else self.static_log_odds
        if dynamic or timestamp_s is None:
            layer[occupied] = np.maximum(layer[occupied], 0.0)
            layer[occupied] += occupied_delta
        else:
            new_temporal_hit = self._prepare_static_observation(
                occupied, float(timestamp_s)
            )
            layer[new_temporal_hit] = np.maximum(layer[new_temporal_hit], 0.0)
            layer[new_temporal_hit] += occupied_delta
        np.clip(layer, -5.0, 5.0, out=layer)
        self.record_observed_mask(occupied)
        self._touch()
        observation = {
            "kind": "dynamic_endpoint_only" if dynamic else "static_endpoint_only",
            "label": str(label),
            "score": confidence,
            "points": accepted,
            "occupied_cells": int(np.count_nonzero(occupied)),
            "free_space_updated": False,
        }
        if timestamp_s is not None:
            observation["timestamp_s"] = float(timestamp_s)
        self.observations.append(observation)

    def update_dynamic_prediction(
        self,
        predicted_points: Iterable[tuple[float, float, float, float]],
        *,
        track_id: int,
        label: str,
        velocity_xy_mps: tuple[float, float],
    ) -> int:
        """Add an occupied-only probabilistic corridor for one dynamic track.

        Each point is ``(x_m, y_m, radius_m, confidence)``. Unlike a sensor
        ray, a forecast contains no free-space evidence; overlapping forecast
        disks from the same track/frame contribute only their maximum score.
        """
        evidence = np.zeros((self.rows, self.cols), dtype=np.float32)
        serialized = []
        for x_m, y_m, radius_m, confidence in predicted_points:
            values = (float(x_m), float(y_m), float(radius_m), float(confidence))
            if not all(math.isfinite(value) for value in values):
                raise ValueError("dynamic prediction values must be finite")
            x, y, radius, score = values
            if radius <= 0.0 or not 0.0 <= score <= 1.0:
                raise ValueError("prediction radius must be positive and confidence in [0, 1]")
            centre = self.world_to_cell(x, y)
            if centre is None:
                continue
            row0, col0 = centre
            radius_cells = int(math.ceil(radius / self.config.resolution_m))
            for row in range(max(0, row0 - radius_cells), min(self.rows, row0 + radius_cells + 1)):
                for col in range(max(0, col0 - radius_cells), min(self.cols, col0 + radius_cells + 1)):
                    cell_x, cell_y = self.cell_to_world(row, col)
                    if math.hypot(cell_x - x, cell_y - y) <= radius:
                        evidence[row, col] = max(evidence[row, col], score)
            serialized.append([x, y, radius, score])
        occupied = evidence > 0.0
        if not np.any(occupied):
            return 0
        proposed = _logit(self.config.occupied_probability) * evidence[occupied]
        before = self.dynamic_prediction_log_odds[occupied].copy()
        self.dynamic_prediction_log_odds[occupied] = np.maximum(before, proposed)
        changed = not np.array_equal(before, self.dynamic_prediction_log_odds[occupied])
        if changed:
            self._touch()
        self.observations.append({
            "kind": "dynamic_prediction",
            "track_id": int(track_id),
            "label": str(label),
            "velocity_xy_mps": [float(velocity_xy_mps[0]), float(velocity_xy_mps[1])],
            "points": serialized,
            "occupied_cells": int(np.count_nonzero(occupied)),
        })
        return int(np.count_nonzero(occupied))

    def clear_dynamic_predictions(self) -> int:
        """Remove the previous frame's forecast layer without touching observations."""
        occupied = int(np.count_nonzero(self.dynamic_prediction_log_odds))
        if occupied:
            self.dynamic_prediction_log_odds.fill(0.0)
            self._touch()
        return occupied

    def _prepare_litter_observation(
        self, observed: np.ndarray, timestamp_s: float | None
    ) -> np.ndarray:
        """Prepare a spatially associated, once-per-frame litter hit mask.

        Confirmed cells persist until a cleaning ACK. Only evidence below the
        configured confirmation count is time limited, so a vehicle can leave
        a real target behind and still route back to it later. Nearby recent
        unconfirmed evidence is moved to the latest footprint before the new
        temporal hit is applied, tolerating bounded projection jitter without
        allowing duplicate detections at one timestamp to count as two frames.
        """
        if not observed.any():
            return observed.copy()
        if timestamp_s is None:
            return observed.copy()
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("litter timestamp_s must be nonnegative and finite")
        if self.config.litter_confirmation_hits < 1:
            raise ValueError("litter_confirmation_hits must be at least one")
        if self.config.litter_confirmation_window_s <= 0.0:
            raise ValueError("litter_confirmation_window_s must be positive")
        if self.config.litter_confirmation_radius_m < 0.0:
            raise ValueError("litter_confirmation_radius_m must be non-negative")
        finite = np.isfinite(self.litter_last_seen_s)
        if np.any(finite & (timestamp < self.litter_last_seen_s)):
            raise ValueError("litter timestamps must not move backwards")
        stale = (
            observed
            & finite
            & ((timestamp - self.litter_last_seen_s) > self.config.litter_confirmation_window_s)
            & (self.litter_hits < self.config.litter_confirmation_hits)
        )
        if stale.any():
            self.litter_score[stale] = 0.0
            self.litter_hits[stale] = 0
            self.litter_last_seen_s[stale] = np.nan
            self.litter_revision[stale] = 0

        candidate = (
            np.isfinite(self.litter_last_seen_s)
            & (self.litter_last_seen_s < timestamp)
            & ((timestamp - self.litter_last_seen_s) <= self.config.litter_confirmation_window_s)
            & (self.litter_hits > 0)
            & (self.litter_hits < self.config.litter_confirmation_hits)
        )
        associated = np.zeros_like(observed)
        radius_cells = self.config.litter_confirmation_radius_m / self.config.resolution_m
        if candidate.any() and radius_cells > 0.0:
            previous_components = _mask_components(candidate)
            observed_components = _mask_components(observed)
            observed_labels = np.full(observed.shape, -1, dtype=np.int32)
            for observed_index, current_cells in enumerate(observed_components):
                observed_labels[current_cells[:, 0], current_cells[:, 1]] = observed_index
            possible_matches: list[tuple[float, int, int]] = []
            maximum_squared = radius_cells * radius_cells + 1e-9
            window = int(math.ceil(radius_cells))
            offsets = [
                (dr, dc, float(dr * dr + dc * dc))
                for dr in range(-window, window + 1)
                for dc in range(-window, window + 1)
                if dr * dr + dc * dc <= maximum_squared
            ]
            for previous_index, previous_cells in enumerate(previous_components):
                closest: dict[int, float] = {}
                for row, col in previous_cells:
                    for dr, dc, distance_squared in offsets:
                        other_row, other_col = int(row) + dr, int(col) + dc
                        if not (0 <= other_row < self.rows and 0 <= other_col < self.cols):
                            continue
                        observed_index = int(observed_labels[other_row, other_col])
                        if observed_index < 0:
                            continue
                        closest[observed_index] = min(
                            distance_squared,
                            closest.get(observed_index, math.inf),
                        )
                possible_matches.extend(
                    (distance_squared, previous_index, observed_index)
                    for observed_index, distance_squared in closest.items()
                )
            used_previous: set[int] = set()
            used_observed: set[int] = set()
            for _, previous_index, observed_index in sorted(possible_matches):
                if previous_index in used_previous or observed_index in used_observed:
                    continue
                used_previous.add(previous_index)
                used_observed.add(observed_index)
                previous_cells = previous_components[previous_index]
                current_cells = observed_components[observed_index]
                previous_rows, previous_cols = previous_cells[:, 0], previous_cells[:, 1]
                current_rows, current_cols = current_cells[:, 0], current_cells[:, 1]
                seed_hits = int(self.litter_hits[previous_rows, previous_cols].max())
                seed_score = float(self.litter_score[previous_rows, previous_cols].max())
                self.litter_hits[current_rows, current_cols] = np.maximum(
                    self.litter_hits[current_rows, current_cols], seed_hits,
                )
                self.litter_score[current_rows, current_cols] = np.maximum(
                    self.litter_score[current_rows, current_cols], seed_score,
                )
                associated[previous_rows, previous_cols] = True
        if associated.any():
            retired = associated & ~observed
            self.litter_hits[retired] = 0
            self.litter_score[retired] = 0.0
            self.litter_last_seen_s[retired] = np.nan
            self.litter_revision[retired] = 0

        previous = self.litter_last_seen_s[observed].copy()
        new_temporal_hit = observed.copy()
        new_temporal_hit[observed] = ~np.isfinite(previous) | (timestamp > previous)
        self.litter_last_seen_s[observed] = timestamp
        return new_temporal_hit

    def _apply_litter_evidence(
        self,
        observed: np.ndarray,
        score: float,
        timestamp_s: float | None,
    ) -> None:
        new_temporal_hit = self._prepare_litter_observation(observed, timestamp_s)
        if new_temporal_hit.any():
            self.litter_score[new_temporal_hit] += float(score)
            self.litter_hits[new_temporal_hit] = np.minimum(
                self.litter_hits[new_temporal_hit].astype(np.uint32) + 1,
                np.iinfo(np.uint16).max,
            ).astype(np.uint16)
        duplicate_same_frame = observed & ~new_temporal_hit
        if duplicate_same_frame.any():
            self.litter_score[duplicate_same_frame] = np.maximum(
                self.litter_score[duplicate_same_frame], float(score)
            )
        self.litter_revision[observed] = self.revision + 1

    def prune_unconfirmed_litter(self, timestamp_s: float) -> int:
        """Remove expired one-off litter evidence while retaining confirmed targets."""
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("litter timestamp_s must be nonnegative and finite")
        if self.config.litter_confirmation_hits < 1:
            raise ValueError("litter_confirmation_hits must be at least one")
        if self.config.litter_confirmation_window_s <= 0.0:
            raise ValueError("litter_confirmation_window_s must be positive")
        finite = np.isfinite(self.litter_last_seen_s)
        if np.any(finite & (self.litter_last_seen_s > timestamp)):
            raise ValueError("litter prune timestamp precedes existing evidence")
        expired = (
            finite
            & ((timestamp - self.litter_last_seen_s) > self.config.litter_confirmation_window_s)
            & (self.litter_hits > 0)
            & (self.litter_hits < self.config.litter_confirmation_hits)
        )
        count = int(np.count_nonzero(expired))
        if count:
            self.litter_score[expired] = 0.0
            self.litter_hits[expired] = 0
            self.litter_last_seen_s[expired] = np.nan
            self.litter_revision[expired] = 0
            self._touch()
            self.observations.append({
                "kind": "litter_unconfirmed_expired",
                "timestamp_s": timestamp,
                "cleared_cells": count,
            })
        return count

    def _apply_candidate_litter_evidence(
        self,
        observed: np.ndarray,
        score: float,
        timestamp_s: float,
    ) -> None:
        probability = float(score)
        timestamp = float(timestamp_s)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("candidate litter score must be finite and in [0, 1]")
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("candidate litter timestamp_s must be nonnegative and finite")
        finite = np.isfinite(self.candidate_litter_last_seen_s)
        if np.any(finite & (timestamp < self.candidate_litter_last_seen_s)):
            raise ValueError("candidate litter timestamps must not move backwards")
        stale_here = observed & finite & (
            (timestamp - self.candidate_litter_last_seen_s)
            > self.config.litter_confirmation_window_s
        )
        if stale_here.any():
            self.candidate_litter_score[stale_here] = 0.0
            self.candidate_litter_hits[stale_here] = 0
            self.candidate_litter_last_seen_s[stale_here] = np.nan
        previous = self.candidate_litter_last_seen_s[observed].copy()
        new_temporal_hit = observed.copy()
        new_temporal_hit[observed] = ~np.isfinite(previous) | (timestamp > previous)
        if new_temporal_hit.any():
            self.candidate_litter_score[new_temporal_hit] += probability
            self.candidate_litter_hits[new_temporal_hit] = np.minimum(
                self.candidate_litter_hits[new_temporal_hit].astype(np.uint32) + 1,
                np.iinfo(np.uint16).max,
            ).astype(np.uint16)
        duplicate_same_frame = observed & ~new_temporal_hit
        if duplicate_same_frame.any():
            self.candidate_litter_score[duplicate_same_frame] = np.maximum(
                self.candidate_litter_score[duplicate_same_frame], probability
            )
        self.candidate_litter_last_seen_s[observed] = timestamp
        np.clip(self.candidate_litter_score, 0.0, 5.0, out=self.candidate_litter_score)

    def prune_candidate_litter(self, timestamp_s: float) -> int:
        """Expire every unverified candidate; candidates never become route targets by age."""
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("candidate litter prune timestamp must be nonnegative and finite")
        if not math.isfinite(self.config.candidate_litter_ttl_s) or self.config.candidate_litter_ttl_s <= 0.0:
            raise ValueError("candidate_litter_ttl_s must be positive and finite")
        finite = np.isfinite(self.candidate_litter_last_seen_s)
        if np.any(finite & (timestamp < self.candidate_litter_last_seen_s)):
            raise ValueError("candidate litter prune timestamp precedes existing evidence")
        expired = finite & (
            (timestamp - self.candidate_litter_last_seen_s) > self.config.candidate_litter_ttl_s
        )
        count = int(np.count_nonzero(expired))
        if count:
            self.candidate_litter_score[expired] = 0.0
            self.candidate_litter_hits[expired] = 0
            self.candidate_litter_last_seen_s[expired] = np.nan
            self._touch()
            self.observations.append({
                "kind": "candidate_litter_expired",
                "timestamp_s": timestamp,
                "cleared_cells": count,
            })
        return count

    def update_candidate_litter(
        self,
        points_xy: Iterable[tuple[float, float]],
        *,
        label: str,
        score: float,
        timestamp_s: float,
    ) -> None:
        """Record an unverified garbage-like target without authorizing cleaning."""
        accepted = []
        observed = np.zeros((self.rows, self.cols), dtype=bool)
        for point in points_xy:
            cell = self.world_to_cell(*point)
            if cell is None:
                continue
            row, col = cell
            observed[
                max(0, row - 1):min(self.rows, row + 2),
                max(0, col - 1):min(self.cols, col + 2),
            ] = True
            accepted.append([float(point[0]), float(point[1])])
        if not accepted:
            return
        self._apply_candidate_litter_evidence(observed, score, timestamp_s)
        self.record_observed_mask(observed)
        self._touch()
        self.observations.append({
            "kind": "candidate_litter",
            "label": str(label),
            "score": float(score),
            "timestamp_s": float(timestamp_s),
            "points": accepted,
            "occupied_cells": int(np.count_nonzero(observed)),
        })

    def promote_candidate_litter(
        self,
        center_xy: tuple[float, float],
        radius_m: float,
        *,
        label: str,
        timestamp_s: float,
        traversable_surface: bool,
        within_cleaner_capacity: bool,
        hazard_clear: bool,
        verification_source: str,
    ) -> int:
        """Move temporally confirmed candidates into the planner-visible layer.

        All three semantic gates are mandatory.  This API deliberately has no
        permissive default so a detector class alone cannot authorize motion.
        """
        if radius_m <= 0.0 or not math.isfinite(radius_m):
            raise ValueError("candidate promotion radius_m must be positive and finite")
        source = str(verification_source).strip()
        if not source:
            raise ValueError("candidate promotion requires a non-empty verification_source")
        failed = [
            name for name, passed in (
                ("traversable_surface", traversable_surface),
                ("within_cleaner_capacity", within_cleaner_capacity),
                ("hazard_clear", hazard_clear),
            ) if passed is not True
        ]
        if failed:
            raise ValueError("candidate promotion gates failed: " + ", ".join(failed))
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("candidate promotion timestamp_s must be nonnegative and finite")
        if self.config.litter_confirmation_hits < 1:
            raise ValueError("litter_confirmation_hits must be at least one")
        center = self.world_to_cell(float(center_xy[0]), float(center_xy[1]))
        if center is None:
            return 0
        radius_cells = int(math.ceil(radius_m / self.config.resolution_m))
        row0, col0 = center
        region = np.zeros((self.rows, self.cols), dtype=bool)
        for row in range(max(0, row0 - radius_cells), min(self.rows, row0 + radius_cells + 1)):
            for col in range(max(0, col0 - radius_cells), min(self.cols, col0 + radius_cells + 1)):
                if math.hypot(row - row0, col - col0) <= radius_cells:
                    region[row, col] = True
        eligible = region & (
            self.candidate_litter_hits >= self.config.litter_confirmation_hits
        )
        count = int(np.count_nonzero(eligible))
        if not count:
            return 0
        existing_time = self.litter_last_seen_s[eligible]
        if np.any(np.isfinite(existing_time) & (existing_time > timestamp)):
            raise ValueError("candidate promotion timestamp precedes existing litter evidence")
        self.litter_score[eligible] = np.maximum(
            self.litter_score[eligible], self.candidate_litter_score[eligible]
        )
        self.litter_hits[eligible] = np.maximum(
            self.litter_hits[eligible], self.candidate_litter_hits[eligible]
        )
        self.litter_last_seen_s[eligible] = timestamp
        self.litter_revision[eligible] = self.revision + 1
        self.candidate_litter_score[eligible] = 0.0
        self.candidate_litter_hits[eligible] = 0
        self.candidate_litter_last_seen_s[eligible] = np.nan
        self._touch()
        self.observations.append({
            "kind": "candidate_litter_promoted",
            "label": str(label),
            "timestamp_s": timestamp,
            "center": [float(center_xy[0]), float(center_xy[1])],
            "radius_m": float(radius_m),
            "promoted_cells": count,
            "gates": {
                "traversable_surface": True,
                "within_cleaner_capacity": True,
                "hazard_clear": True,
            },
            "verification_source": source,
        })
        return count

    def update_litter(
        self,
        points_xy: Iterable[tuple[float, float]],
        *,
        label: str,
        score: float,
        timestamp_s: float | None = None,
    ) -> None:
        accepted = []
        observed = np.zeros((self.rows, self.cols), dtype=bool)
        for point in points_xy:
            cell = self.world_to_cell(*point)
            if cell is None:
                continue
            row, col = cell
            row_slice = slice(max(0, row - 1), min(self.rows, row + 2))
            col_slice = slice(max(0, col - 1), min(self.cols, col + 2))
            observed[row_slice, col_slice] = True
            accepted.append([float(point[0]), float(point[1])])
        # A contact band may contain many projected pixels from the same
        # detection. Count it once per cell so minimum_litter_observations is
        # temporal confirmation rather than a same-frame pixel vote.
        if observed.any():
            self._apply_litter_evidence(observed, score, timestamp_s)
            self.record_observed_mask(observed)
        np.clip(self.litter_score, 0.0, 5.0, out=self.litter_score)
        if accepted:
            self._touch()
            observation = {"kind": "litter", "label": label, "score": score, "points": accepted}
            if timestamp_s is not None:
                observation["timestamp_s"] = float(timestamp_s)
            self.observations.append(observation)

    def update_litter_polygon(
        self,
        points_xy: Iterable[tuple[float, float]],
        *,
        label: str,
        score: float,
        timestamp_s: float | None = None,
    ) -> None:
        """Fill a ground-surface litter footprint such as a fallen-leaf pile."""
        accepted = [(float(x), float(y)) for x, y in points_xy]
        cells = [self.world_to_cell(x, y) for x, y in accepted]
        cells = [cell for cell in cells if cell is not None]
        if len(cells) < 3:
            self.update_litter(accepted, label=label, score=score, timestamp_s=timestamp_s)
            return
        mask = Image.new("1", (self.cols, self.rows), 0)
        ImageDraw.Draw(mask).polygon([(col, row) for row, col in cells], fill=1)
        footprint = np.asarray(mask, dtype=bool)
        self._apply_litter_evidence(footprint, score, timestamp_s)
        self.record_observed_mask(footprint)
        np.clip(self.litter_score, 0.0, 5.0, out=self.litter_score)
        self._touch()
        observation = {
            "kind": "litter_footprint", "label": label, "score": score,
            "points": [list(point) for point in accepted],
            "filled_cells": int(footprint.sum()),
        }
        if timestamp_s is not None:
            observation["timestamp_s"] = float(timestamp_s)
        self.observations.append(observation)

    def mark_litter_cleaned(
        self,
        center_xy: tuple[float, float],
        radius_m: float,
        *,
        maximum_source_revision: int | None = None,
        commit_id: str | None = None,
    ) -> int:
        """Clear litter evidence only after the corresponding clean action ACK."""
        if radius_m <= 0.0:
            raise ValueError("radius_m must be positive")
        if maximum_source_revision is not None and maximum_source_revision < 0:
            raise ValueError("maximum_source_revision must be non-negative")
        if commit_id is not None:
            commit_id = str(commit_id).strip()
            if not commit_id:
                raise ValueError("commit_id must be non-empty")
            if commit_id in self.cleaning_commit_ids:
                raise ValueError(f"cleaning ACK was already committed: {commit_id}")
        center = self.world_to_cell(*center_xy)
        if center is None:
            return 0
        radius_cells = int(math.ceil(radius_m / self.config.resolution_m))
        row0, col0 = center
        cleared = 0
        for row in range(max(0, row0 - radius_cells), min(self.rows, row0 + radius_cells + 1)):
            for col in range(max(0, col0 - radius_cells), min(self.cols, col0 + radius_cells + 1)):
                cell_xy = self.cell_to_world(row, col)
                if math.dist(cell_xy, center_xy) > radius_m + 1e-12:
                    continue
                if (
                    maximum_source_revision is not None
                    and self.litter_revision[row, col] > maximum_source_revision
                ):
                    continue
                if self.litter_score[row, col] > 0.0 or self.litter_hits[row, col] > 0:
                    cleared += 1
                self.litter_score[row, col] = 0.0
                self.litter_hits[row, col] = 0
                self.litter_last_seen_s[row, col] = np.nan
                self.litter_revision[row, col] = 0
        if commit_id is not None:
            self.cleaning_commit_ids.add(commit_id)
        self.observations.append({
            "kind": "cleaned",
            "center": [float(center_xy[0]), float(center_xy[1])],
            "radius_m": float(radius_m),
            "cleared_cells": cleared,
            "maximum_source_revision": maximum_source_revision,
            "commit_id": commit_id,
        })
        self._touch()
        return cleared

    def probabilities(self, dynamic: bool = False) -> np.ndarray:
        layer = (
            np.where(
                self.dynamic_prediction_log_odds > 0.0,
                np.maximum(self.dynamic_log_odds, self.dynamic_prediction_log_odds),
                self.dynamic_log_odds,
            )
            if dynamic
            else self.static_log_odds
        )
        return 1.0 / (1.0 + np.exp(-layer))

    def render(self, path: str) -> None:
        static_p = self.probabilities(False)
        dynamic_p = self.probabilities(True)
        rgb = np.full((self.rows, self.cols, 3), 127, dtype=np.uint8)
        known_free = np.minimum(static_p, dynamic_p) < 0.42
        rgb[known_free] = (245, 245, 245)
        rgb[self.candidate_litter_score > 0.0] = (245, 185, 35)
        rgb[static_p > 0.62] = (25, 25, 25)
        rgb[dynamic_p > 0.62] = (220, 45, 45)
        rgb[self.litter_score > 0.40] = (45, 180, 75)
        Image.fromarray(rgb).save(path)

    def metadata(self) -> dict:
        return {
            "frame": "map",
            "resolution_m": self.config.resolution_m,
            "width_cells": self.cols,
            "height_cells": self.rows,
            "origin_xy_m": [self.config.origin_x_m, self.config.origin_y_m],
            "lineage_id": self.lineage_id,
            "revision": self.revision,
            "coverage_revision": self.coverage_revision,
            "observed_cells": int(np.count_nonzero(self.observed_mask)),
            "observations": self.observations,
        }

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            static_log_odds=self.static_log_odds,
            static_hits=self.static_hits,
            static_last_seen_s=self.static_last_seen_s,
            static_visible_misses=self.static_visible_misses,
            static_last_miss_s=self.static_last_miss_s,
            dynamic_log_odds=self.dynamic_log_odds,
            dynamic_prediction_log_odds=self.dynamic_prediction_log_odds,
            litter_score=self.litter_score,
            litter_hits=self.litter_hits,
            litter_last_seen_s=self.litter_last_seen_s,
            litter_revision=self.litter_revision,
            candidate_litter_score=self.candidate_litter_score,
            candidate_litter_hits=self.candidate_litter_hits,
            candidate_litter_last_seen_s=self.candidate_litter_last_seen_s,
            observed_mask=self.observed_mask,
            coverage_revision=np.asarray(self.coverage_revision, dtype=np.int64),
            cleaning_commit_ids=np.asarray(json.dumps(sorted(self.cleaning_commit_ids))),
            config=np.asarray(json.dumps(asdict(self.config))),
            observations=np.asarray(json.dumps(self.observations)),
            revision=np.asarray(self.revision, dtype=np.int64),
            lineage_id=np.asarray(self.lineage_id),
        )

    @classmethod
    def load(cls, path: str) -> "SemanticOccupancyGrid":
        with np.load(path, allow_pickle=False) as payload:
            grid = cls(GridConfig(**json.loads(str(payload["config"].item()))))
            grid.revision = int(payload["revision"].item()) if "revision" in payload.files else 0
            grid.coverage_revision = (
                int(payload["coverage_revision"].item())
                if "coverage_revision" in payload.files else 0
            )
            if grid.coverage_revision < 0:
                raise ValueError("coverage_revision must be nonnegative")
            if "lineage_id" in payload.files:
                lineage_id = str(payload["lineage_id"].item())
                if (
                    len(lineage_id) != 32
                    or any(character not in "0123456789abcdef" for character in lineage_id)
                ):
                    raise ValueError("map lineage_id must be 32 lowercase hexadecimal characters")
                grid.lineage_id = lineage_id
            expected = (grid.rows, grid.cols)
            for name in ("static_log_odds", "dynamic_log_odds", "litter_score"):
                value = np.asarray(payload[name], dtype=np.float32)
                if value.shape != expected:
                    raise ValueError(f"{name} has shape {value.shape}, expected {expected}")
                setattr(grid, name, value.copy())
            if "static_hits" in payload.files:
                static_hits = np.asarray(payload["static_hits"], dtype=np.uint16)
                if static_hits.shape != expected:
                    raise ValueError(f"static_hits has shape {static_hits.shape}, expected {expected}")
                grid.static_hits = static_hits.copy()
            if "static_last_seen_s" in payload.files:
                static_last_seen = np.asarray(payload["static_last_seen_s"], dtype=np.float64)
                if static_last_seen.shape != expected:
                    raise ValueError(
                        f"static_last_seen_s has shape {static_last_seen.shape}, expected {expected}"
                    )
                grid.static_last_seen_s = static_last_seen.copy()
            if "static_visible_misses" in payload.files:
                static_visible_misses = np.asarray(
                    payload["static_visible_misses"], dtype=np.uint16
                )
                if static_visible_misses.shape != expected:
                    raise ValueError(
                        f"static_visible_misses has shape {static_visible_misses.shape}, expected {expected}"
                    )
                grid.static_visible_misses = static_visible_misses.copy()
            if "static_last_miss_s" in payload.files:
                static_last_miss = np.asarray(
                    payload["static_last_miss_s"], dtype=np.float64
                )
                if static_last_miss.shape != expected:
                    raise ValueError(
                        f"static_last_miss_s has shape {static_last_miss.shape}, expected {expected}"
                    )
                grid.static_last_miss_s = static_last_miss.copy()
            if "dynamic_prediction_log_odds" in payload.files:
                prediction = np.asarray(payload["dynamic_prediction_log_odds"], dtype=np.float32)
                if prediction.shape != expected:
                    raise ValueError(
                        f"dynamic_prediction_log_odds has shape {prediction.shape}, expected {expected}"
                    )
                grid.dynamic_prediction_log_odds = prediction.copy()
            if "litter_hits" in payload.files:
                litter_hits = np.asarray(payload["litter_hits"], dtype=np.uint16)
                if litter_hits.shape != expected:
                    raise ValueError(f"litter_hits has shape {litter_hits.shape}, expected {expected}")
                grid.litter_hits = litter_hits.copy()
            else:
                # Old map files did not persist observation counts. Preserve
                # their planned targets as one confirmed observation.
                grid.litter_hits = (grid.litter_score > 0.0).astype(np.uint16)
            if "litter_last_seen_s" in payload.files:
                litter_last_seen = np.asarray(payload["litter_last_seen_s"], dtype=np.float64)
                if litter_last_seen.shape != expected:
                    raise ValueError(
                        f"litter_last_seen_s has shape {litter_last_seen.shape}, expected {expected}"
                    )
                grid.litter_last_seen_s = litter_last_seen.copy()
            if "litter_revision" in payload.files:
                litter_revision = np.asarray(payload["litter_revision"], dtype=np.int64)
                if litter_revision.shape != expected:
                    raise ValueError(
                        f"litter_revision has shape {litter_revision.shape}, expected {expected}"
                    )
                if np.any(litter_revision < 0) or np.any(litter_revision > grid.revision):
                    raise ValueError("litter_revision contains values outside the map history")
                grid.litter_revision = litter_revision.copy()
            else:
                grid.litter_revision = np.where(
                    grid.litter_score > 0.0, grid.revision, 0
                ).astype(np.int64)
            for name, dtype in (
                ("candidate_litter_score", np.float32),
                ("candidate_litter_hits", np.uint16),
                ("candidate_litter_last_seen_s", np.float64),
            ):
                if name not in payload.files:
                    continue
                value = np.asarray(payload[name], dtype=dtype)
                if value.shape != expected:
                    raise ValueError(f"{name} has shape {value.shape}, expected {expected}")
                setattr(grid, name, value.copy())
            if "observed_mask" in payload.files:
                observed_mask = np.asarray(payload["observed_mask"])
                if observed_mask.shape != expected:
                    raise ValueError(
                        f"observed_mask has shape {observed_mask.shape}, expected {expected}"
                    )
                if observed_mask.dtype != np.bool_:
                    raise ValueError("observed_mask must be boolean")
                grid.observed_mask = observed_mask.copy()
            else:
                # Legacy maps had no explicit coverage layer. Recover only
                # cells with concrete evidence; neutral cells remain unknown.
                grid.observed_mask = (
                    (grid.static_log_odds != 0.0)
                    | (grid.dynamic_log_odds != 0.0)
                    | (grid.dynamic_prediction_log_odds != 0.0)
                    | (grid.litter_score != 0.0)
                    | (grid.candidate_litter_score != 0.0)
                )
            if "cleaning_commit_ids" in payload.files:
                commit_ids = json.loads(str(payload["cleaning_commit_ids"].item()))
                if not isinstance(commit_ids, list) or any(
                    not isinstance(value, str) or not value for value in commit_ids
                ):
                    raise ValueError("cleaning_commit_ids must be a list of non-empty strings")
                if len(commit_ids) != len(set(commit_ids)):
                    raise ValueError("cleaning_commit_ids contains duplicates")
                grid.cleaning_commit_ids = set(commit_ids)
            grid.observations = json.loads(str(payload["observations"].item()))
        return grid

    def update_from_vehicle_points(
        self,
        pose: Pose2D,
        points_vehicle: Iterable[tuple[float, float]],
        *,
        kind: str,
        label: str,
        score: float,
        dynamic: bool = False,
        timestamp_s: float | None = None,
    ) -> None:
        map_points = [pose.vehicle_to_map(p) for p in points_vehicle]
        if kind == "litter":
            self.update_litter(
                map_points, label=label, score=score, timestamp_s=timestamp_s
            )
        else:
            self.update_obstacle(
                (pose.x_m, pose.y_m),
                map_points,
                dynamic=dynamic,
                label=label,
                score=score,
                timestamp_s=timestamp_s,
            )
