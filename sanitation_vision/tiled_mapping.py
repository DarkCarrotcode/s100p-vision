from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import uuid

import numpy as np

from .mapping import GridConfig, SemanticOccupancyGrid


_CELL_LAYERS: tuple[tuple[str, np.dtype], ...] = (
    ("static_log_odds", np.dtype(np.float32)),
    ("static_hits", np.dtype(np.uint16)),
    ("static_last_seen_s", np.dtype(np.float64)),
    ("static_visible_misses", np.dtype(np.uint16)),
    ("static_last_miss_s", np.dtype(np.float64)),
    ("dynamic_log_odds", np.dtype(np.float32)),
    ("dynamic_prediction_log_odds", np.dtype(np.float32)),
    ("litter_score", np.dtype(np.float32)),
    ("litter_hits", np.dtype(np.uint16)),
    ("litter_last_seen_s", np.dtype(np.float64)),
    ("litter_revision", np.dtype(np.int64)),
    ("candidate_litter_score", np.dtype(np.float32)),
    ("candidate_litter_hits", np.dtype(np.uint16)),
    ("candidate_litter_last_seen_s", np.dtype(np.float64)),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hex_lineage(value: str) -> bool:
    return len(value) == 32 and all(character in "0123456789abcdef" for character in value)


@dataclass
class _Tile:
    grid: SemanticOccupancyGrid
    observed_mask: np.ndarray


@dataclass(frozen=True)
class TiledMapWindow:
    """A dense, planner-compatible view materialized from a sparse global map."""

    grid: SemanticOccupancyGrid
    observed_mask: np.ndarray
    requested_center_xy_m: tuple[float, float]
    bounds_xy_m: tuple[float, float, float, float]

    @property
    def observed_area_m2(self) -> float:
        return round(
            float(np.count_nonzero(self.observed_mask)) * self.grid.config.resolution_m**2,
            9,
        )


@dataclass(frozen=True)
class GlobalLitterRegion:
    region_id: str
    centroid_xy_m: tuple[float, float]
    peak_xy_m: tuple[float, float]
    bounds_xy_m: tuple[float, float, float, float]
    cell_count: int
    area_m2: float
    total_score: float
    peak_score: float
    maximum_hits: int
    latest_litter_revision: int

    def to_dict(self) -> dict:
        return {
            "region_id": self.region_id,
            "centroid_xy_m": list(self.centroid_xy_m),
            "peak_xy_m": list(self.peak_xy_m),
            "bounds_xy_m": list(self.bounds_xy_m),
            "cell_count": self.cell_count,
            "area_m2": self.area_m2,
            "total_score": self.total_score,
            "peak_score": self.peak_score,
            "maximum_hits": self.maximum_hits,
            "latest_litter_revision": self.latest_litter_revision,
        }


class TiledSemanticMap:
    """Sparse persistent atlas of fixed-size semantic occupancy-grid tiles.

    The perception stack continues to update a small ``SemanticOccupancyGrid``.
    A caller then commits only cells covered by that frame or local submap via an
    explicit observation mask.  A newest observed cell replaces the previous
    atlas state; an unobserved zero can therefore never erase old evidence.
    Local windows retain the atlas lineage/revision and can be passed directly to
    ``EnergyAwarePlanner``.
    """

    schema = "sanitation-tiled-semantic-map/1"

    def __init__(
        self,
        *,
        tile_size_m: float = 20.0,
        anchor_x_m: float = 0.0,
        anchor_y_m: float = 0.0,
        grid_template: GridConfig | None = None,
    ) -> None:
        template = grid_template or GridConfig()
        values = (tile_size_m, anchor_x_m, anchor_y_m, template.resolution_m)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("tile geometry must be finite")
        if tile_size_m <= 0.0 or template.resolution_m <= 0.0:
            raise ValueError("tile size and resolution must be positive")
        ratio = tile_size_m / template.resolution_m
        rounded = round(ratio)
        if rounded < 1 or not math.isclose(ratio, rounded, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("tile_size_m must be an integer multiple of resolution_m")
        self.tile_size_m = float(tile_size_m)
        self.anchor_x_m = float(anchor_x_m)
        self.anchor_y_m = float(anchor_y_m)
        self.cells_per_tile = int(rounded)
        self.grid_template = replace(
            template,
            width_m=self.tile_size_m,
            height_m=self.tile_size_m,
            origin_x_m=0.0,
            origin_y_m=0.0,
        )
        self.tiles: dict[tuple[int, int], _Tile] = {}
        self.lineage_id = uuid.uuid4().hex
        self.revision = 0
        self.timestamp_s: float | None = None
        self.ingest_events: list[dict] = []
        self._snapshots: dict[str, str] = {}
        self.cleaning_commit_ids: set[str] = set()

    @property
    def resolution_m(self) -> float:
        return self.grid_template.resolution_m

    def _tile_origin(self, tile_x: int, tile_y: int) -> tuple[float, float]:
        return (
            self.anchor_x_m + tile_x * self.tile_size_m,
            self.anchor_y_m + tile_y * self.tile_size_m,
        )

    def _new_tile(self, tile_x: int, tile_y: int) -> _Tile:
        origin_x, origin_y = self._tile_origin(tile_x, tile_y)
        config = replace(
            self.grid_template,
            origin_x_m=origin_x,
            origin_y_m=origin_y,
        )
        grid = SemanticOccupancyGrid(config)
        grid.lineage_id = self.lineage_id
        grid.revision = self.revision
        return _Tile(
            grid=grid,
            observed_mask=grid.observed_mask,
        )

    def _get_or_create_tile(self, tile_x: int, tile_y: int) -> _Tile:
        key = (int(tile_x), int(tile_y))
        tile = self.tiles.get(key)
        if tile is None:
            tile = self._new_tile(*key)
            self.tiles[key] = tile
        return tile

    def _validate_source(self, source: SemanticOccupancyGrid) -> None:
        if not _is_hex_lineage(source.lineage_id):
            raise ValueError("source map lineage_id must be 32 lowercase hexadecimal characters")
        if source.revision < 0:
            raise ValueError("source map revision must be nonnegative")
        if not math.isclose(
            source.config.resolution_m,
            self.resolution_m,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("source map resolution differs from tiled map resolution")
        for value, anchor, name in (
            (source.config.origin_x_m, self.anchor_x_m, "origin_x_m"),
            (source.config.origin_y_m, self.anchor_y_m, "origin_y_m"),
        ):
            offset_cells = (value - anchor) / self.resolution_m
            if not math.isclose(offset_cells, round(offset_cells), rel_tol=0.0, abs_tol=1e-8):
                raise ValueError(f"source {name} is not aligned to the global cell lattice")
        source_semantics = asdict(source.config)
        atlas_semantics = asdict(self.grid_template)
        for geometry_key in ("width_m", "height_m", "origin_x_m", "origin_y_m"):
            source_semantics.pop(geometry_key)
            atlas_semantics.pop(geometry_key)
        if source_semantics != atlas_semantics:
            raise ValueError("source semantic grid parameters differ from tiled map parameters")

    @staticmethod
    def infer_observed_mask(source: SemanticOccupancyGrid) -> np.ndarray:
        """Infer cells with actual evidence when no sensor footprint is supplied.

        An explicit mask is preferred because a genuinely observed neutral cell
        cannot be distinguished from an untouched cell in a legacy local grid.
        """
        observed = np.asarray(source.observed_mask, dtype=bool).copy()
        for name, _ in _CELL_LAYERS:
            values = np.asarray(getattr(source, name))
            if np.issubdtype(values.dtype, np.floating):
                if name.endswith("_s"):
                    observed |= np.isfinite(values)
                else:
                    observed |= values != 0.0
            else:
                observed |= values != 0
        return observed

    @staticmethod
    def _snapshot_fingerprint(source: SemanticOccupancyGrid, observed: np.ndarray) -> str:
        digest = hashlib.sha256()
        digest.update(json.dumps(asdict(source.config), sort_keys=True).encode("utf-8"))
        digest.update(source.lineage_id.encode("ascii"))
        digest.update(str(source.revision).encode("ascii"))
        digest.update(str(source.coverage_revision).encode("ascii"))
        digest.update(np.ascontiguousarray(observed, dtype=np.uint8).tobytes())
        for name, dtype in _CELL_LAYERS:
            values = np.ascontiguousarray(getattr(source, name), dtype=dtype)
            digest.update(name.encode("ascii"))
            digest.update(values.tobytes())
        return digest.hexdigest()

    def ingest_local_grid(
        self,
        source: SemanticOccupancyGrid,
        *,
        observed_mask: np.ndarray | None = None,
        source_id: str,
    ) -> dict:
        """Commit a local snapshot into the atlas and return its audit event."""
        self._validate_source(source)
        source_name = str(source_id).strip()
        if not source_name:
            raise ValueError("source_id must be non-empty")
        observed = (
            self.infer_observed_mask(source)
            if observed_mask is None
            else np.asarray(observed_mask, dtype=bool)
        )
        expected = (source.rows, source.cols)
        if observed.shape != expected:
            raise ValueError(f"observed_mask has shape {observed.shape}, expected {expected}")
        fingerprint = self._snapshot_fingerprint(source, observed)
        previous = self._snapshots.get(source_name)
        if previous is not None:
            if previous != fingerprint:
                raise ValueError("source_id was reused with different map content")
            raise ValueError("source_id snapshot was already ingested")
        rows, cols = np.nonzero(observed)
        if rows.size == 0:
            raise ValueError("local snapshot contains no observed cells")

        resolution = self.resolution_m
        global_x = np.rint(
            (source.config.origin_x_m - self.anchor_x_m) / resolution
        ).astype(np.int64) + cols.astype(np.int64)
        source_y_from_bottom = source.rows - 1 - rows
        global_y = np.rint(
            (source.config.origin_y_m - self.anchor_y_m) / resolution
        ).astype(np.int64) + source_y_from_bottom.astype(np.int64)
        tile_x = np.floor_divide(global_x, self.cells_per_tile)
        tile_y = np.floor_divide(global_y, self.cells_per_tile)
        next_revision = self.revision + 1
        touched_tiles: list[list[int]] = []
        tile_keys = np.unique(np.stack((tile_x, tile_y), axis=1), axis=0)
        for tile_key in tile_keys:
            tx, ty = (int(tile_key[0]), int(tile_key[1]))
            select = (tile_x == tx) & (tile_y == ty)
            destination_cols = global_x[select] - tx * self.cells_per_tile
            destination_y_from_bottom = global_y[select] - ty * self.cells_per_tile
            destination_rows = self.cells_per_tile - 1 - destination_y_from_bottom
            source_rows = rows[select]
            source_cols = cols[select]
            tile = self._get_or_create_tile(tx, ty)
            for name, dtype in _CELL_LAYERS:
                destination = getattr(tile.grid, name)
                values = np.asarray(getattr(source, name), dtype=dtype)[source_rows, source_cols]
                if name == "litter_revision":
                    values = np.where(values > 0, next_revision, 0).astype(np.int64)
                destination[destination_rows, destination_cols] = values
            tile.observed_mask[destination_rows, destination_cols] = True
            tile.grid.observed_mask[destination_rows, destination_cols] = True
            tile.grid.lineage_id = self.lineage_id
            touched_tiles.append([tx, ty])

        self.revision = next_revision
        self.cleaning_commit_ids.update(source.cleaning_commit_ids)
        for tile in self.tiles.values():
            tile.grid.lineage_id = self.lineage_id
            tile.grid.revision = self.revision
            tile.grid.cleaning_commit_ids = set(self.cleaning_commit_ids)
        self._snapshots[source_name] = fingerprint
        min_x = self.anchor_x_m + int(global_x.min()) * resolution
        min_y = self.anchor_y_m + int(global_y.min()) * resolution
        max_x = self.anchor_x_m + (int(global_x.max()) + 1) * resolution
        max_y = self.anchor_y_m + (int(global_y.max()) + 1) * resolution
        event = {
            "atlas_revision": self.revision,
            "source_id": source_name,
            "source_lineage_id": source.lineage_id,
            "source_revision": source.revision,
            "source_coverage_revision": source.coverage_revision,
            "source_fingerprint_sha256": fingerprint,
            "observed_cells": int(rows.size),
            "observed_area_m2": round(float(rows.size) * resolution**2, 9),
            "observed_bounds_xy_m": [min_x, min_y, max_x, max_y],
            "touched_tiles": touched_tiles,
        }
        self.ingest_events.append(event)
        return dict(event)

    def extract_window(
        self,
        center_xy_m: tuple[float, float],
        *,
        width_m: float = 40.0,
        height_m: float = 40.0,
    ) -> TiledMapWindow:
        values = (*center_xy_m, width_m, height_m)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("window geometry must be finite")
        if width_m <= 0.0 or height_m <= 0.0:
            raise ValueError("window dimensions must be positive")
        resolution = self.resolution_m
        cols = int(math.ceil(width_m / resolution))
        rows = int(math.ceil(height_m / resolution))
        x0_cell = math.floor((center_xy_m[0] - width_m / 2.0 - self.anchor_x_m) / resolution)
        y0_cell = math.floor((center_xy_m[1] - height_m / 2.0 - self.anchor_y_m) / resolution)
        origin_x = self.anchor_x_m + x0_cell * resolution
        origin_y = self.anchor_y_m + y0_cell * resolution
        config = replace(
            self.grid_template,
            width_m=cols * resolution,
            height_m=rows * resolution,
            origin_x_m=origin_x,
            origin_y_m=origin_y,
        )
        result = SemanticOccupancyGrid(config)
        result.lineage_id = self.lineage_id
        result.revision = self.revision
        observed = np.zeros((rows, cols), dtype=bool)

        output_rows, output_cols = np.indices((rows, cols), dtype=np.int64)
        global_x = x0_cell + output_cols
        global_y = y0_cell + (rows - 1 - output_rows)
        tile_x = np.floor_divide(global_x, self.cells_per_tile)
        tile_y = np.floor_divide(global_y, self.cells_per_tile)
        for tx, ty in np.unique(np.stack((tile_x.ravel(), tile_y.ravel()), axis=1), axis=0):
            key = (int(tx), int(ty))
            tile = self.tiles.get(key)
            if tile is None:
                continue
            select = (tile_x == tx) & (tile_y == ty)
            local_cols = global_x[select] - int(tx) * self.cells_per_tile
            local_y_from_bottom = global_y[select] - int(ty) * self.cells_per_tile
            local_rows = self.cells_per_tile - 1 - local_y_from_bottom
            for name, dtype in _CELL_LAYERS:
                getattr(result, name)[select] = np.asarray(
                    getattr(tile.grid, name), dtype=dtype
                )[local_rows, local_cols]
            observed[select] = tile.observed_mask[local_rows, local_cols]
        result.cleaning_commit_ids = set(self.cleaning_commit_ids)
        result.observed_mask = observed.copy()
        result.coverage_revision = self.revision
        result.observations = [{
            "kind": "tiled_map_window",
            "atlas_lineage_id": self.lineage_id,
            "atlas_revision": self.revision,
            "observed_cells": int(np.count_nonzero(observed)),
        }]
        return TiledMapWindow(
            grid=result,
            observed_mask=observed,
            requested_center_xy_m=(float(center_xy_m[0]), float(center_xy_m[1])),
            bounds_xy_m=(origin_x, origin_y, origin_x + cols * resolution, origin_y + rows * resolution),
        )

    def coverage_summary(self) -> dict:
        observed_cells = sum(int(np.count_nonzero(tile.observed_mask)) for tile in self.tiles.values())
        allocated_cells = len(self.tiles) * self.cells_per_tile**2
        bounds: list[float] | None = None
        for (tx, ty), tile in self.tiles.items():
            rows, cols = np.nonzero(tile.observed_mask)
            if rows.size == 0:
                continue
            x_indices = tx * self.cells_per_tile + cols
            y_indices = ty * self.cells_per_tile + (self.cells_per_tile - 1 - rows)
            candidate = [
                self.anchor_x_m + int(x_indices.min()) * self.resolution_m,
                self.anchor_y_m + int(y_indices.min()) * self.resolution_m,
                self.anchor_x_m + (int(x_indices.max()) + 1) * self.resolution_m,
                self.anchor_y_m + (int(y_indices.max()) + 1) * self.resolution_m,
            ]
            if bounds is None:
                bounds = candidate
            else:
                bounds = [
                    min(bounds[0], candidate[0]), min(bounds[1], candidate[1]),
                    max(bounds[2], candidate[2]), max(bounds[3], candidate[3]),
                ]
        return {
            "tile_count": len(self.tiles),
            "observed_cells": observed_cells,
            "observed_area_m2": round(observed_cells * self.resolution_m**2, 9),
            "allocated_cells": allocated_cells,
            "allocated_area_m2": round(allocated_cells * self.resolution_m**2, 9),
            "observed_bounds_xy_m": bounds,
        }

    def confirmed_litter_regions(
        self,
        *,
        litter_threshold: float = 0.40,
        minimum_litter_observations: int = 2,
    ) -> list[GlobalLitterRegion]:
        """Cluster planner-visible litter across tile boundaries.

        Candidate evidence is intentionally not consulted.  The work is
        proportional to confirmed litter cells rather than allocated map area.
        """
        threshold = float(litter_threshold)
        minimum_hits = int(minimum_litter_observations)
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("litter_threshold must be positive and finite")
        if minimum_hits < 1:
            raise ValueError("minimum_litter_observations must be at least one")
        cells: dict[tuple[int, int], tuple[float, int, int]] = {}
        size = self.cells_per_tile
        for (tile_x, tile_y), tile in self.tiles.items():
            eligible = (
                (tile.grid.litter_score >= threshold)
                & (tile.grid.litter_hits >= minimum_hits)
            )
            for row, col in np.argwhere(eligible):
                global_x = tile_x * size + int(col)
                global_y = tile_y * size + (size - 1 - int(row))
                cells[(global_x, global_y)] = (
                    float(tile.grid.litter_score[row, col]),
                    int(tile.grid.litter_hits[row, col]),
                    int(tile.grid.litter_revision[row, col]),
                )
        remaining = set(cells)
        components: list[list[tuple[int, int]]] = []
        while remaining:
            seed = min(remaining, key=lambda item: (item[1], item[0]))
            remaining.remove(seed)
            stack = [seed]
            component = []
            while stack:
                current = stack.pop()
                component.append(current)
                for delta_y in (-1, 0, 1):
                    for delta_x in (-1, 0, 1):
                        if delta_x == 0 and delta_y == 0:
                            continue
                        neighbor = (current[0] + delta_x, current[1] + delta_y)
                        if neighbor in remaining:
                            remaining.remove(neighbor)
                            stack.append(neighbor)
            components.append(component)

        regions = []
        resolution = self.resolution_m
        for component in components:
            ordered = sorted(component, key=lambda item: (item[1], item[0]))
            scores = [cells[cell][0] for cell in ordered]
            total_score = float(sum(scores))
            world_centers = [
                (
                    self.anchor_x_m + (cell[0] + 0.5) * resolution,
                    self.anchor_y_m + (cell[1] + 0.5) * resolution,
                )
                for cell in ordered
            ]
            centroid_x = sum(point[0] * score for point, score in zip(world_centers, scores)) / total_score
            centroid_y = sum(point[1] * score for point, score in zip(world_centers, scores)) / total_score
            peak_index = min(
                range(len(ordered)),
                key=lambda index: (
                    -cells[ordered[index]][0],
                    -cells[ordered[index]][1],
                    ordered[index][1],
                    ordered[index][0],
                ),
            )
            min_x = min(cell[0] for cell in ordered)
            min_y = min(cell[1] for cell in ordered)
            max_x = max(cell[0] for cell in ordered)
            max_y = max(cell[1] for cell in ordered)
            identity = hashlib.sha256(json.dumps(
                {
                    "atlas_lineage_id": self.lineage_id,
                    "cells": ordered,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")).hexdigest()[:16]
            regions.append(GlobalLitterRegion(
                region_id=identity,
                centroid_xy_m=(round(centroid_x, 9), round(centroid_y, 9)),
                peak_xy_m=(
                    round(world_centers[peak_index][0], 9),
                    round(world_centers[peak_index][1], 9),
                ),
                bounds_xy_m=(
                    round(self.anchor_x_m + min_x * resolution, 9),
                    round(self.anchor_y_m + min_y * resolution, 9),
                    round(self.anchor_x_m + (max_x + 1) * resolution, 9),
                    round(self.anchor_y_m + (max_y + 1) * resolution, 9),
                ),
                cell_count=len(ordered),
                area_m2=round(len(ordered) * resolution**2, 9),
                total_score=round(total_score, 9),
                peak_score=round(max(scores), 9),
                maximum_hits=max(cells[cell][1] for cell in ordered),
                latest_litter_revision=max(cells[cell][2] for cell in ordered),
            ))
        return sorted(regions, key=lambda region: (-region.total_score, region.region_id))

    def estimated_resident_bytes(self) -> int:
        """Return NumPy payload bytes; Python/runtime overhead is intentionally excluded."""
        return sum(
            tile.observed_mask.nbytes
            + sum(np.asarray(getattr(tile.grid, name)).nbytes for name, _ in _CELL_LAYERS)
            for tile in self.tiles.values()
        )

    def decay_dynamic(self, elapsed_s: float) -> None:
        if not math.isfinite(elapsed_s) or elapsed_s < 0.0:
            raise ValueError("elapsed_s must be nonnegative and finite")
        active_tiles = [
            tile for tile in self.tiles.values()
            if np.any(tile.grid.dynamic_log_odds != 0.0)
            or np.any(tile.grid.dynamic_prediction_log_odds != 0.0)
        ]
        if not active_tiles:
            if self.timestamp_s is not None:
                self.timestamp_s += elapsed_s
            return
        for tile in active_tiles:
            tile.grid.decay_dynamic(elapsed_s)
            tile.grid.clear_dynamic_predictions()
        self.revision += 1
        if self.timestamp_s is not None:
            self.timestamp_s += elapsed_s
        for tile in self.tiles.values():
            tile.grid.revision = self.revision

    def advance_time(self, timestamp_s: float) -> None:
        """Advance every inactive tile to one monotonic map time.

        Dynamic predictions are one-frame forecasts and are cleared whenever
        positive time elapses.  Measured dynamic occupancy uses the configured
        physical half-life.  A legacy checkpoint with dynamic state but no
        timestamp is rejected because its safe decay interval is unknowable.
        """
        timestamp = float(timestamp_s)
        if not math.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("tiled map timestamp_s must be nonnegative and finite")
        if self.timestamp_s is None:
            has_dynamic_state = any(
                np.any(tile.grid.dynamic_log_odds != 0.0)
                or np.any(tile.grid.dynamic_prediction_log_odds != 0.0)
                for tile in self.tiles.values()
            )
            if has_dynamic_state:
                raise ValueError(
                    "cannot time-align a legacy tiled map with dynamic state and no timestamp"
                )
            self._validate_litter_prune_time(timestamp)
            self.timestamp_s = timestamp
        else:
            if timestamp < self.timestamp_s:
                raise ValueError("tiled map timestamps must not move backwards")
            self._validate_litter_prune_time(timestamp)
            elapsed = timestamp - self.timestamp_s
            if elapsed > 0.0:
                self.decay_dynamic(elapsed)
        self.prune_candidate_litter(timestamp)
        self.prune_unconfirmed_litter(timestamp)

    def _validate_litter_prune_time(self, timestamp_s: float) -> None:
        for tile in self.tiles.values():
            for layer, description in (
                (tile.grid.candidate_litter_last_seen_s, "candidate litter"),
                (tile.grid.litter_last_seen_s, "litter"),
            ):
                finite = np.isfinite(layer)
                if np.any(finite & (timestamp_s < layer)):
                    raise ValueError(
                        f"tiled map timestamp precedes existing {description} evidence"
                    )

    def prune_candidate_litter(self, timestamp_s: float) -> int:
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("timestamp_s must be nonnegative and finite")
        if (
            not math.isfinite(self.grid_template.candidate_litter_ttl_s)
            or self.grid_template.candidate_litter_ttl_s <= 0.0
        ):
            raise ValueError("candidate_litter_ttl_s must be positive and finite")
        # Validate every tile before mutating any tile so a stale caller cannot
        # leave a partially pruned atlas.
        for tile in self.tiles.values():
            finite = np.isfinite(tile.grid.candidate_litter_last_seen_s)
            if np.any(finite & (timestamp_s < tile.grid.candidate_litter_last_seen_s)):
                raise ValueError("candidate litter prune timestamp precedes existing evidence")
        cleared = 0
        changed = False
        for tile in self.tiles.values():
            count = tile.grid.prune_candidate_litter(timestamp_s)
            cleared += count
            changed |= count > 0
        if changed:
            self.revision += 1
            for tile in self.tiles.values():
                tile.grid.revision = self.revision
        return cleared

    def prune_unconfirmed_litter(self, timestamp_s: float) -> int:
        if not math.isfinite(timestamp_s) or timestamp_s < 0.0:
            raise ValueError("timestamp_s must be nonnegative and finite")
        if self.grid_template.litter_confirmation_hits < 1:
            raise ValueError("litter_confirmation_hits must be at least one")
        if self.grid_template.litter_confirmation_window_s <= 0.0:
            raise ValueError("litter_confirmation_window_s must be positive")
        for tile in self.tiles.values():
            finite = np.isfinite(tile.grid.litter_last_seen_s)
            if np.any(finite & (timestamp_s < tile.grid.litter_last_seen_s)):
                raise ValueError("litter prune timestamp precedes existing evidence")
        cleared = 0
        changed = False
        for tile in self.tiles.values():
            count = tile.grid.prune_unconfirmed_litter(timestamp_s)
            cleared += count
            changed |= count > 0
        if changed:
            self.revision += 1
            for tile in self.tiles.values():
                tile.grid.revision = self.revision
        return cleared

    def save(self, directory: str | Path) -> Path:
        root = Path(directory)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty tiled map directory: {root}")
        root.mkdir(parents=True, exist_ok=True)
        tile_directory = root / "tiles"
        tile_directory.mkdir(exist_ok=True)
        tile_records = []
        for (tx, ty), tile in sorted(self.tiles.items()):
            grid_name = f"tile_{tx}_{ty}.npz"
            mask_name = f"tile_{tx}_{ty}_observed.npy"
            grid_path = tile_directory / grid_name
            mask_path = tile_directory / mask_name
            tile.grid.save(str(grid_path))
            np.save(mask_path, tile.observed_mask, allow_pickle=False)
            tile_records.append({
                "tile_xy": [tx, ty],
                "grid": {
                    "path": f"tiles/{grid_name}",
                    "bytes": grid_path.stat().st_size,
                    "sha256": _sha256(grid_path),
                },
                "observed_mask": {
                    "path": f"tiles/{mask_name}",
                    "bytes": mask_path.stat().st_size,
                    "sha256": _sha256(mask_path),
                },
                "observed_cells": int(np.count_nonzero(tile.observed_mask)),
            })
        manifest = {
            "schema": self.schema,
            "frame": "map",
            "lineage_id": self.lineage_id,
            "revision": self.revision,
            "timestamp_s": self.timestamp_s,
            "tile_size_m": self.tile_size_m,
            "cells_per_tile": self.cells_per_tile,
            "anchor_xy_m": [self.anchor_x_m, self.anchor_y_m],
            "grid_template": asdict(self.grid_template),
            "coverage": self.coverage_summary(),
            "ingest_events": self.ingest_events,
            "cleaning_commit_ids": sorted(self.cleaning_commit_ids),
            "tiles": tile_records,
        }
        manifest_path = root / "manifest.json"
        temporary = root / "manifest.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        temporary.replace(manifest_path)
        return manifest_path

    @classmethod
    def load(cls, directory: str | Path) -> "TiledSemanticMap":
        root = Path(directory).resolve()
        manifest_path = root / "manifest.json"
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema") != cls.schema or payload.get("frame") != "map":
            raise ValueError("unsupported tiled semantic map manifest")
        lineage = str(payload.get("lineage_id", ""))
        if not _is_hex_lineage(lineage):
            raise ValueError("tiled map lineage_id must be 32 lowercase hexadecimal characters")
        template = GridConfig(**payload["grid_template"])
        anchor = payload["anchor_xy_m"]
        atlas = cls(
            tile_size_m=float(payload["tile_size_m"]),
            anchor_x_m=float(anchor[0]),
            anchor_y_m=float(anchor[1]),
            grid_template=template,
        )
        if int(payload.get("cells_per_tile", -1)) != atlas.cells_per_tile:
            raise ValueError("manifest cells_per_tile disagrees with tile geometry")
        atlas.lineage_id = lineage
        atlas.revision = int(payload.get("revision", -1))
        if atlas.revision < 0:
            raise ValueError("tiled map revision must be nonnegative")
        raw_timestamp = payload.get("timestamp_s")
        atlas.timestamp_s = None if raw_timestamp is None else float(raw_timestamp)
        if atlas.timestamp_s is not None and (
            not math.isfinite(atlas.timestamp_s) or atlas.timestamp_s < 0.0
        ):
            raise ValueError("tiled map timestamp_s must be nonnegative and finite")
        events = payload.get("ingest_events", [])
        if not isinstance(events, list):
            raise ValueError("ingest_events must be a list")
        atlas.ingest_events = events
        commit_ids = payload.get("cleaning_commit_ids", [])
        if (
            not isinstance(commit_ids, list)
            or any(not isinstance(value, str) or not value for value in commit_ids)
            or len(commit_ids) != len(set(commit_ids))
        ):
            raise ValueError("cleaning_commit_ids must be a unique list of non-empty strings")
        atlas.cleaning_commit_ids = set(commit_ids)
        for event in events:
            key = str(event["source_id"])
            if not key:
                raise ValueError("ingest history contains an empty source_id")
            fingerprint = str(event["source_fingerprint_sha256"])
            if key in atlas._snapshots:
                raise ValueError("duplicate source_id in ingest history")
            if len(fingerprint) != 64:
                raise ValueError("invalid source snapshot fingerprint")
            atlas._snapshots[key] = fingerprint

        seen_tiles: set[tuple[int, int]] = set()
        for record in payload.get("tiles", []):
            tx, ty = (int(record["tile_xy"][0]), int(record["tile_xy"][1]))
            key = (tx, ty)
            if key in seen_tiles:
                raise ValueError("duplicate tile coordinate in manifest")
            seen_tiles.add(key)
            resolved_paths = []
            for artifact_name in ("grid", "observed_mask"):
                artifact = record[artifact_name]
                relative = Path(str(artifact["path"]))
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("tile artifact path must stay inside the map directory")
                path = (root / relative).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("tile artifact path escapes the map directory")
                if path.stat().st_size != int(artifact["bytes"]):
                    raise ValueError(f"tile artifact byte count mismatch: {relative}")
                if _sha256(path) != str(artifact["sha256"]):
                    raise ValueError(f"tile artifact SHA-256 mismatch: {relative}")
                resolved_paths.append(path)
            grid = SemanticOccupancyGrid.load(str(resolved_paths[0]))
            expected_origin = atlas._tile_origin(tx, ty)
            expected_config = replace(
                atlas.grid_template,
                origin_x_m=expected_origin[0], origin_y_m=expected_origin[1],
            )
            if grid.config != expected_config:
                raise ValueError("tile grid config disagrees with manifest coordinate")
            if grid.lineage_id != atlas.lineage_id or grid.revision != atlas.revision:
                raise ValueError("tile history identity disagrees with atlas manifest")
            if grid.cleaning_commit_ids != atlas.cleaning_commit_ids:
                raise ValueError("tile cleaning commit history disagrees with atlas manifest")
            mask = np.load(resolved_paths[1], allow_pickle=False)
            if mask.shape != (atlas.cells_per_tile, atlas.cells_per_tile):
                raise ValueError("tile observed mask has the wrong shape")
            if mask.dtype != np.bool_:
                raise ValueError("tile observed mask must be boolean")
            if int(np.count_nonzero(mask)) != int(record["observed_cells"]):
                raise ValueError("tile observed-cell count disagrees with manifest")
            if not np.array_equal(grid.observed_mask, mask):
                raise ValueError("tile grid coverage layer disagrees with observed-mask artifact")
            grid.observed_mask = mask.copy()
            atlas.tiles[key] = _Tile(grid=grid, observed_mask=grid.observed_mask)
        if atlas.coverage_summary() != payload.get("coverage"):
            raise ValueError("tiled map coverage summary disagrees with stored tiles")
        return atlas
