from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import heapq
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from .tiled_mapping import GlobalLitterRegion, TiledMapWindow, TiledSemanticMap


_NEIGHBORS: tuple[tuple[int, int], ...] = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)


def _dilate(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    if radius_cells <= 0:
        return np.asarray(mask, dtype=bool).copy()
    rows, cols = mask.shape
    padded = np.pad(mask, radius_cells, constant_values=False)
    output = np.zeros_like(mask, dtype=bool)
    for dr in range(-radius_cells, radius_cells + 1):
        remaining = radius_cells * radius_cells - dr * dr
        max_dc = int(math.floor(math.sqrt(max(0, remaining))))
        for dc in range(-max_dc, max_dc + 1):
            output |= padded[
                radius_cells + dr : radius_cells + dr + rows,
                radius_cells + dc : radius_cells + dc + cols,
            ]
    return output


@dataclass(frozen=True)
class AtlasGridNavigationConfig:
    obstacle_probability: float = 0.62
    static_clearance_m: float = 0.60
    dynamic_clearance_m: float = 1.00
    near_obstacle_margin_m: float = 0.30
    near_obstacle_cost_per_m: float = 0.65
    unknown_policy: str = "blocked"
    unknown_cost_per_m: float = 3.0
    goal_tolerance_m: float = 0.50
    bounds_margin_m: float = 2.0
    maximum_window_cells: int = 2_000_000
    maximum_expansions: int = 2_000_000
    search_strategy: str = "auto"
    astar_region_limit: int = 4
    provenance: Mapping[str, Any] = field(default_factory=dict, compare=False)


class AtlasGridNavigationPlanner:
    """Generate collision-aware development navigation costs from a tiled atlas.

    This is an auditable software-stage planner, not a replacement for a
    qualified Nav2/global-navigation stack. It deliberately emits development
    provenance and never claims target-vehicle path qualification.
    """

    schema = "sanitation-global-navigation-costs/1"
    identity_schema = "sanitation-global-navigation-costs-identity/1"

    def __init__(
        self,
        atlas: TiledSemanticMap,
        config: AtlasGridNavigationConfig | None = None,
    ) -> None:
        self.atlas = atlas
        self.config = config or AtlasGridNavigationConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        if not (
            math.isfinite(self.config.obstacle_probability)
            and 0.0 < self.config.obstacle_probability < 1.0
        ):
            raise ValueError("obstacle_probability must be finite and in (0, 1)")
        if self.atlas.grid_template.occupied_probability <= self.config.obstacle_probability:
            raise ValueError(
                "atlas occupied_probability must exceed navigation obstacle_probability"
            )
        for name in (
            "static_clearance_m",
            "dynamic_clearance_m",
            "near_obstacle_margin_m",
            "near_obstacle_cost_per_m",
            "unknown_cost_per_m",
            "goal_tolerance_m",
            "bounds_margin_m",
        ):
            value = float(getattr(self.config, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be nonnegative and finite")
        if self.config.unknown_policy not in {"blocked", "penalized_development"}:
            raise ValueError("unknown_policy must be blocked or penalized_development")
        if self.config.maximum_window_cells < 1:
            raise ValueError("maximum_window_cells must be positive")
        if self.config.maximum_expansions < 1:
            raise ValueError("maximum_expansions must be positive")
        if self.config.search_strategy not in {"auto", "dijkstra", "astar_per_region"}:
            raise ValueError(
                "search_strategy must be auto, dijkstra or astar_per_region"
            )
        if self.config.astar_region_limit < 1:
            raise ValueError("astar_region_limit must be positive")

    @classmethod
    def computed_report_id(cls, report: Mapping[str, Any]) -> str:
        payload = dict(report)
        payload.pop("report_id", None)
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]

    @classmethod
    def verify_report_id(cls, report: Mapping[str, Any]) -> None:
        if report.get("identity_schema") != cls.identity_schema:
            raise ValueError("global navigation report lacks the current identity schema")
        if report.get("report_id") != cls.computed_report_id(report):
            raise ValueError("global navigation report_id does not match its content")

    @staticmethod
    def _validate_start(start_xy_m: tuple[float, float]) -> tuple[float, float]:
        start = (float(start_xy_m[0]), float(start_xy_m[1]))
        if not all(math.isfinite(value) for value in start):
            raise ValueError("global navigation start coordinates must be finite")
        return start

    def _window_for(
        self,
        start: tuple[float, float],
        regions: Sequence[GlobalLitterRegion],
    ) -> TiledMapWindow:
        if regions:
            min_x = min([start[0], *(region.bounds_xy_m[0] for region in regions)])
            min_y = min([start[1], *(region.bounds_xy_m[1] for region in regions)])
            max_x = max([start[0], *(region.bounds_xy_m[2] for region in regions)])
            max_y = max([start[1], *(region.bounds_xy_m[3] for region in regions)])
        else:
            min_x = max_x = start[0]
            min_y = max_y = start[1]
        margin = max(
            self.config.bounds_margin_m,
            self.config.static_clearance_m,
            self.config.dynamic_clearance_m,
            self.config.goal_tolerance_m,
        ) + self.atlas.resolution_m
        min_x -= margin
        min_y -= margin
        max_x += margin
        max_y += margin
        resolution = self.atlas.resolution_m
        width = max(resolution, max_x - min_x)
        height = max(resolution, max_y - min_y)
        cols = int(math.ceil(width / resolution))
        rows = int(math.ceil(height / resolution))
        if rows * cols > self.config.maximum_window_cells:
            raise ValueError(
                f"global navigation window has {rows * cols} cells, exceeding "
                f"maximum_window_cells={self.config.maximum_window_cells}"
            )
        center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0)
        return self.atlas.extract_window(center, width_m=width, height_m=height)

    def _navigation_layers(
        self,
        window: TiledMapWindow,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        grid = window.grid
        static_raw = grid.probabilities(False) >= self.config.obstacle_probability
        dynamic_raw = grid.probabilities(True) >= self.config.obstacle_probability
        resolution = grid.config.resolution_m
        cell_guard = resolution * math.sqrt(2.0) / 2.0
        static_radius = int(math.ceil(
            (self.config.static_clearance_m + (cell_guard if self.config.static_clearance_m else 0.0))
            / resolution
        ))
        dynamic_radius = int(math.ceil(
            (self.config.dynamic_clearance_m + (cell_guard if self.config.dynamic_clearance_m else 0.0))
            / resolution
        ))
        blocked = _dilate(static_raw, static_radius) | _dilate(dynamic_raw, dynamic_radius)
        # The extracted raster is only a bounded view of the atlas. Keep an
        # inflation-width halo unavailable so a path cannot exploit missing
        # obstacle context just outside the window edge.
        border_guard = max(1, static_radius, dynamic_radius)
        border_guard = min(border_guard, max(1, min(blocked.shape) // 2))
        blocked[:border_guard, :] = True
        blocked[-border_guard:, :] = True
        blocked[:, :border_guard] = True
        blocked[:, -border_guard:] = True
        if self.config.unknown_policy == "blocked":
            blocked |= ~window.observed_mask
        near_radius = int(math.ceil(self.config.near_obstacle_margin_m / resolution))
        near = _dilate(blocked, near_radius) & ~blocked
        return blocked, near, static_raw, dynamic_raw

    def _goal_candidates(
        self,
        window: TiledMapWindow,
        blocked: np.ndarray,
        region: GlobalLitterRegion,
    ) -> list[tuple[int, int]]:
        center = window.grid.world_to_cell(*region.centroid_xy_m)
        if center is None:
            return []
        radius = max(0, int(math.ceil(
            self.config.goal_tolerance_m / window.grid.config.resolution_m
        )))
        candidates: list[tuple[int, int]] = []
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if math.hypot(dr, dc) > radius + 1e-12:
                    continue
                row, col = center[0] + dr, center[1] + dc
                if not (0 <= row < blocked.shape[0] and 0 <= col < blocked.shape[1]):
                    continue
                if blocked[row, col]:
                    continue
                if self.config.unknown_policy == "blocked" and not window.observed_mask[row, col]:
                    continue
                candidates.append((row, col))
        return candidates

    def _build_report(
        self,
        *,
        start: tuple[float, float],
        window: TiledMapWindow,
        blocked: np.ndarray,
        near: np.ndarray,
        static_raw: np.ndarray,
        dynamic_raw: np.ndarray,
        costs_m: Mapping[str, float | None],
        paths: Mapping[str, Mapping[str, Any]],
        expansions: int,
        truncated: bool,
        search_complete: bool,
        algorithm: str,
    ) -> dict:
        rows, cols = blocked.shape
        window_numpy_bytes = sum(
            value.nbytes
            for value in vars(window.grid).values()
            if isinstance(value, np.ndarray)
        ) + window.observed_mask.nbytes
        # Both implemented strategies keep the same peak NumPy working set:
        # four boolean map layers, two float64 costs, one int64 parent array
        # and one boolean closed/finalized layer. A* reuses this per region.
        search_numpy_bytes = sum(
            array.nbytes for array in (blocked, near, static_raw, dynamic_raw)
        ) + rows * cols * (
            np.dtype(np.float64).itemsize * 2
            + np.dtype(np.int64).itemsize
            + np.dtype(bool).itemsize
        )
        planner_name = (
            "atlas-grid-astar-development"
            if "astar" in algorithm
            else "atlas-grid-dijkstra-development"
        )
        report = {
            "schema": self.schema,
            "identity_schema": self.identity_schema,
            "atlas_lineage_id": self.atlas.lineage_id,
            "atlas_revision": self.atlas.revision,
            "atlas_timestamp_s": self.atlas.timestamp_s,
            "start_xy_m": list(start),
            "costs_m": dict(costs_m),
            "paths": {key: dict(value) for key, value in paths.items()},
            "window": {
                "bounds_xy_m": list(window.bounds_xy_m),
                "rows": rows,
                "cols": cols,
                "resolution_m": window.grid.config.resolution_m,
                "observed_cells": int(np.count_nonzero(window.observed_mask)),
                "blocked_cells": int(np.count_nonzero(blocked)),
                "static_obstacle_cells": int(np.count_nonzero(static_raw)),
                "dynamic_obstacle_cells": int(np.count_nonzero(dynamic_raw)),
                "window_numpy_bytes": int(window_numpy_bytes),
            },
            "search": {
                "algorithm": algorithm,
                "expanded_cells": int(expansions),
                "truncated": bool(truncated),
                "search_complete": bool(search_complete),
                # Kept for /1 compatibility. For A* it means all requested
                # region searches, not every tolerance-disk cell, completed.
                "all_candidate_cells_resolved": bool(search_complete),
                "search_numpy_bytes": int(search_numpy_bytes),
                "memory_note": (
                    "NumPy peak payload only; excludes Python heap/priority-queue overhead"
                ),
            },
            "config": asdict(self.config),
            "provenance": {
                **dict(self.config.provenance),
                "qualified": False,
                "evidence_scope": "development",
                "paths_safety_validated": False,
                "planner": planner_name,
                "semantics": (
                    "collision-aware atlas software validation only; replace with "
                    "qualified target-vehicle Nav2/global-navigation evidence"
                ),
            },
        }
        report["report_id"] = self.computed_report_id(report)
        return report

    def _astar_one_region(
        self,
        *,
        window: TiledMapWindow,
        blocked: np.ndarray,
        near: np.ndarray,
        start_cell: tuple[int, int],
        region: GlobalLitterRegion,
        candidates: Sequence[tuple[int, int]],
        expansion_budget: int,
    ) -> tuple[float | None, dict, int, bool]:
        if not candidates:
            return None, {
                "status": "no_safe_goal_candidates",
                "region_centroid_xy_m": list(region.centroid_xy_m),
                "goal_candidate_count": 0,
                "route_length_m": None,
                "endpoint_xy_m": None,
                "waypoints_xy_m": [],
            }, 0, False
        if expansion_budget < 1:
            return None, {
                "status": "search_truncated",
                "region_centroid_xy_m": list(region.centroid_xy_m),
                "goal_candidate_count": len(candidates),
                "route_length_m": None,
                "endpoint_xy_m": None,
                "waypoints_xy_m": [],
            }, 0, True

        rows, cols = blocked.shape
        weighted = np.full((rows, cols), np.inf, dtype=np.float64)
        path_length = np.full((rows, cols), np.inf, dtype=np.float64)
        parent = np.full((rows * cols,), -1, dtype=np.int64)
        closed = np.zeros((rows, cols), dtype=bool)
        candidate_set = set(candidates)

        def heuristic(row: int, col: int) -> float:
            return math.dist(
                window.grid.cell_to_world(row, col),
                region.centroid_xy_m,
            )

        weighted[start_cell] = 0.0
        path_length[start_cell] = 0.0
        start_h = heuristic(*start_cell)
        queue: list[tuple[float, float, float, float, int, int]] = [
            (start_h, start_h, 0.0, 0.0, *start_cell)
        ]
        best_endpoint: tuple[int, int] | None = None
        best_objective = math.inf
        expansions = 0
        truncated = False
        while queue:
            estimated_total, _, current_weighted, current_length, row, col = heapq.heappop(queue)
            if closed[row, col]:
                continue
            if (
                current_weighted != weighted[row, col]
                or current_length != path_length[row, col]
            ):
                continue
            if best_endpoint is not None and estimated_total >= best_objective - 1e-12:
                break
            closed[row, col] = True
            expansions += 1
            if (row, col) in candidate_set:
                endpoint_offset = math.dist(
                    window.grid.cell_to_world(row, col), region.centroid_xy_m
                )
                objective = current_weighted + endpoint_offset
                if objective < best_objective - 1e-12:
                    best_objective = objective
                    best_endpoint = (row, col)
            if expansions >= expansion_budget:
                truncated = True
                break
            for dr, dc in _NEIGHBORS:
                nr, nc = row + dr, col + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or blocked[nr, nc]:
                    continue
                if dr and dc and (blocked[row, nc] or blocked[nr, col]):
                    continue
                step_length = window.grid.config.resolution_m * (
                    math.sqrt(2.0) if dr and dc else 1.0
                )
                step_weighted = step_length
                if near[nr, nc]:
                    step_weighted += step_length * self.config.near_obstacle_cost_per_m
                if not window.observed_mask[nr, nc]:
                    step_weighted += step_length * self.config.unknown_cost_per_m
                candidate_weighted = current_weighted + step_weighted
                candidate_length = current_length + step_length
                if (
                    candidate_weighted < weighted[nr, nc] - 1e-12
                    or (
                        abs(candidate_weighted - weighted[nr, nc]) <= 1e-12
                        and candidate_length < path_length[nr, nc]
                    )
                ):
                    weighted[nr, nc] = candidate_weighted
                    path_length[nr, nc] = candidate_length
                    parent[nr * cols + nc] = row * cols + col
                    remaining = heuristic(nr, nc)
                    heapq.heappush(queue, (
                        candidate_weighted + remaining,
                        remaining,
                        candidate_weighted,
                        candidate_length,
                        nr,
                        nc,
                    ))

        if best_endpoint is None:
            status = "search_truncated" if truncated else "unreachable"
            return None, {
                "status": status,
                "region_centroid_xy_m": list(region.centroid_xy_m),
                "goal_candidate_count": len(candidates),
                "route_length_m": None,
                "endpoint_xy_m": None,
                "waypoints_xy_m": [],
            }, expansions, truncated

        endpoint_xy = window.grid.cell_to_world(*best_endpoint)
        endpoint_to_centroid = math.dist(endpoint_xy, region.centroid_xy_m)
        reported_length = float(path_length[best_endpoint] + endpoint_to_centroid)
        cells: list[tuple[int, int]] = []
        flat = best_endpoint[0] * cols + best_endpoint[1]
        start_flat = start_cell[0] * cols + start_cell[1]
        while flat >= 0:
            row, col = divmod(int(flat), cols)
            cells.append((row, col))
            if flat == start_flat:
                break
            flat = int(parent[flat])
        if not cells or cells[-1] != start_cell:
            raise RuntimeError("global A* parent chain does not reach start")
        cells.reverse()
        waypoints = [list(window.grid.cell_to_world(row, col)) for row, col in cells]
        return reported_length, {
            "status": "reachable_search_truncated" if truncated else "reachable",
            "region_centroid_xy_m": list(region.centroid_xy_m),
            "goal_candidate_count": len(candidates),
            "route_length_m": reported_length,
            "grid_path_length_m": float(path_length[best_endpoint]),
            "weighted_search_cost": float(weighted[best_endpoint]),
            "endpoint_to_centroid_m": endpoint_to_centroid,
            "endpoint_xy_m": list(endpoint_xy),
            "waypoints_xy_m": waypoints,
        }, expansions, truncated

    def _plan_costs_astar(
        self,
        *,
        start: tuple[float, float],
        region_list: Sequence[GlobalLitterRegion],
        window: TiledMapWindow,
        blocked: np.ndarray,
        near: np.ndarray,
        static_raw: np.ndarray,
        dynamic_raw: np.ndarray,
        start_cell: tuple[int, int],
        candidates_by_region: Mapping[str, Sequence[tuple[int, int]]],
    ) -> dict:
        costs_m: dict[str, float | None] = {}
        paths: dict[str, dict] = {}
        expansions = 0
        truncated = False
        ordered_regions = sorted(
            region_list,
            key=lambda item: (math.dist(start, item.centroid_xy_m), item.region_id),
        )
        for index, region in enumerate(ordered_regions):
            remaining = max(0, self.config.maximum_expansions - expansions)
            remaining_regions = len(ordered_regions) - index
            region_budget = (
                max(1, remaining // remaining_regions) if remaining > 0 else 0
            )
            cost, path, used, region_truncated = self._astar_one_region(
                window=window,
                blocked=blocked,
                near=near,
                start_cell=start_cell,
                region=region,
                candidates=candidates_by_region[region.region_id],
                expansion_budget=region_budget,
            )
            costs_m[region.region_id] = cost
            paths[region.region_id] = path
            expansions += used
            truncated = truncated or region_truncated
        return self._build_report(
            start=start,
            window=window,
            blocked=blocked,
            near=near,
            static_raw=static_raw,
            dynamic_raw=dynamic_raw,
            costs_m=costs_m,
            paths=paths,
            expansions=expansions,
            truncated=truncated,
            search_complete=not truncated,
            algorithm="eight_connected_astar_per_region_no_corner_cutting",
        )

    def plan_costs(
        self,
        start_xy_m: tuple[float, float],
        regions: Sequence[GlobalLitterRegion],
    ) -> dict:
        start = self._validate_start(start_xy_m)
        region_list = list(regions)
        if len({region.region_id for region in region_list}) != len(region_list):
            raise ValueError("global navigation regions contain duplicate ids")
        window = self._window_for(start, region_list)
        blocked, near, static_raw, dynamic_raw = self._navigation_layers(window)
        start_cell = window.grid.world_to_cell(*start)
        if start_cell is None:
            raise ValueError("global navigation start lies outside extracted window")
        if blocked[start_cell]:
            raise ValueError("global navigation start lies in blocked or unknown space")

        candidates_by_region = {
            region.region_id: self._goal_candidates(window, blocked, region)
            for region in region_list
        }
        strategy = self.config.search_strategy
        if strategy == "auto":
            strategy = (
                "astar_per_region"
                if len(region_list) <= self.config.astar_region_limit
                else "dijkstra"
            )
        if strategy == "astar_per_region":
            return self._plan_costs_astar(
                start=start,
                region_list=region_list,
                window=window,
                blocked=blocked,
                near=near,
                static_raw=static_raw,
                dynamic_raw=dynamic_raw,
                start_cell=start_cell,
                candidates_by_region=candidates_by_region,
            )
        candidate_ids_by_cell: dict[tuple[int, int], list[str]] = {}
        for region_id, candidates in candidates_by_region.items():
            for cell in candidates:
                candidate_ids_by_cell.setdefault(cell, []).append(region_id)

        rows, cols = blocked.shape
        weighted = np.full((rows, cols), np.inf, dtype=np.float64)
        path_length = np.full((rows, cols), np.inf, dtype=np.float64)
        parent = np.full((rows * cols,), -1, dtype=np.int64)
        finalized = np.zeros((rows, cols), dtype=bool)
        weighted[start_cell] = 0.0
        path_length[start_cell] = 0.0
        queue: list[tuple[float, float, int, int]] = [(0.0, 0.0, *start_cell)]
        expansions = 0
        truncated = False
        unresolved_candidate_cells = set(candidate_ids_by_cell)
        while queue and unresolved_candidate_cells:
            current_weighted, current_length, row, col = heapq.heappop(queue)
            if finalized[row, col]:
                continue
            if current_weighted != weighted[row, col] or current_length != path_length[row, col]:
                continue
            finalized[row, col] = True
            expansions += 1
            unresolved_candidate_cells.discard((row, col))
            if expansions >= self.config.maximum_expansions and unresolved_candidate_cells:
                truncated = True
                break
            for dr, dc in _NEIGHBORS:
                nr, nc = row + dr, col + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or blocked[nr, nc]:
                    continue
                if dr and dc and (blocked[row, nc] or blocked[nr, col]):
                    continue
                step_length = window.grid.config.resolution_m * (
                    math.sqrt(2.0) if dr and dc else 1.0
                )
                step_weighted = step_length
                if near[nr, nc]:
                    step_weighted += step_length * self.config.near_obstacle_cost_per_m
                if not window.observed_mask[nr, nc]:
                    step_weighted += step_length * self.config.unknown_cost_per_m
                candidate_weighted = current_weighted + step_weighted
                candidate_length = current_length + step_length
                if (
                    candidate_weighted < weighted[nr, nc] - 1e-12
                    or (
                        abs(candidate_weighted - weighted[nr, nc]) <= 1e-12
                        and candidate_length < path_length[nr, nc]
                    )
                ):
                    weighted[nr, nc] = candidate_weighted
                    path_length[nr, nc] = candidate_length
                    parent[nr * cols + nc] = row * cols + col
                    heapq.heappush(queue, (candidate_weighted, candidate_length, nr, nc))

        costs_m: dict[str, float | None] = {}
        paths: dict[str, dict] = {}
        region_by_id = {region.region_id: region for region in region_list}
        for region_id in sorted(region_by_id):
            region = region_by_id[region_id]
            candidates = candidates_by_region[region_id]
            reached = [cell for cell in candidates if finalized[cell]]
            if not reached:
                status = (
                    "no_safe_goal_candidates"
                    if not candidates
                    else "search_truncated"
                    if truncated
                    else "unreachable"
                )
                costs_m[region_id] = None
                paths[region_id] = {
                    "status": status,
                    "region_centroid_xy_m": list(region.centroid_xy_m),
                    "goal_candidate_count": len(candidates),
                    "route_length_m": None,
                    "endpoint_xy_m": None,
                    "waypoints_xy_m": [],
                }
                continue
            endpoint = min(
                reached,
                key=lambda cell: (
                    weighted[cell]
                    + math.dist(window.grid.cell_to_world(*cell), region.centroid_xy_m),
                    path_length[cell],
                    cell,
                ),
            )
            endpoint_xy = window.grid.cell_to_world(*endpoint)
            endpoint_to_centroid = math.dist(endpoint_xy, region.centroid_xy_m)
            reported_length = float(path_length[endpoint] + endpoint_to_centroid)
            cells = []
            flat = endpoint[0] * cols + endpoint[1]
            start_flat = start_cell[0] * cols + start_cell[1]
            while flat >= 0:
                row, col = divmod(int(flat), cols)
                cells.append((row, col))
                if flat == start_flat:
                    break
                flat = int(parent[flat])
            if not cells or cells[-1] != start_cell:
                raise RuntimeError("global navigation parent chain does not reach start")
            cells.reverse()
            waypoints = [list(window.grid.cell_to_world(row, col)) for row, col in cells]
            costs_m[region_id] = reported_length
            paths[region_id] = {
                "status": "reachable",
                "region_centroid_xy_m": list(region.centroid_xy_m),
                "goal_candidate_count": len(candidates),
                "route_length_m": reported_length,
                "grid_path_length_m": float(path_length[endpoint]),
                "weighted_search_cost": float(weighted[endpoint]),
                "endpoint_to_centroid_m": endpoint_to_centroid,
                "endpoint_xy_m": list(endpoint_xy),
                "waypoints_xy_m": waypoints,
            }

        return self._build_report(
            start=start,
            window=window,
            blocked=blocked,
            near=near,
            static_raw=static_raw,
            dynamic_raw=dynamic_raw,
            costs_m=costs_m,
            paths=paths,
            expansions=expansions,
            truncated=truncated,
            search_complete=not truncated,
            algorithm="eight_connected_dijkstra_no_corner_cutting",
        )

    def render(self, report: Mapping[str, Any], output: str | Path) -> None:
        self.verify_report_id(report)
        bounds = report["window"]["bounds_xy_m"]
        width = float(bounds[2]) - float(bounds[0])
        height = float(bounds[3]) - float(bounds[1])
        center = (
            (float(bounds[0]) + float(bounds[2])) / 2.0,
            (float(bounds[1]) + float(bounds[3])) / 2.0,
        )
        window = self.atlas.extract_window(center, width_m=width, height_m=height)
        blocked, _, static_raw, dynamic_raw = self._navigation_layers(window)
        image = np.full((*blocked.shape, 3), 128, dtype=np.uint8)
        image[window.observed_mask] = (238, 238, 238)
        image[blocked] = (20, 20, 20)
        image[static_raw] = (0, 0, 0)
        image[dynamic_raw] = (230, 45, 45)
        rendered = Image.fromarray(image, mode="RGB")
        draw = ImageDraw.Draw(rendered)
        palette = ((0, 105, 255), (150, 70, 220), (0, 155, 110), (255, 130, 0))
        for index, region_id in enumerate(sorted(report["paths"])):
            path = report["paths"][region_id]
            pixels = []
            for x_m, y_m in path.get("waypoints_xy_m", []):
                cell = window.grid.world_to_cell(float(x_m), float(y_m))
                if cell is not None:
                    pixels.append((cell[1], cell[0]))
            if len(pixels) >= 2:
                draw.line(pixels, fill=palette[index % len(palette)], width=2)
            centroid = window.grid.world_to_cell(*path["region_centroid_xy_m"])
            if centroid is not None:
                row, col = centroid
                draw.ellipse((col - 3, row - 3, col + 3, row + 3), outline=(0, 200, 0), width=2)
        start = window.grid.world_to_cell(*report["start_xy_m"])
        if start is not None:
            row, col = start
            draw.rectangle((col - 3, row - 3, col + 3, row + 3), fill=(255, 220, 0))
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if max(rendered.size) < 800:
            scale = min(8, int(math.ceil(800 / max(rendered.size))))
            rendered = rendered.resize(
                (rendered.width * scale, rendered.height * scale),
                resample=Image.Resampling.NEAREST,
            )
        rendered.save(output_path)
