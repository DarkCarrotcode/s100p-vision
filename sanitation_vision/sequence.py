from __future__ import annotations

from collections import Counter
import json
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .detectors import Detector
from .dynamic_tracking import DynamicObstacleTracker, DynamicTrackerConfig
from .geometry import CameraModel, GroundPlane, Pose2D
from .ground_plane import (
    GroundPlaneBuffer,
    GroundPlaneBufferConfig,
    GroundPlaneUnavailableError,
)
from .mapping import GridConfig, SemanticOccupancyGrid
from .pipeline import PerceptionPipeline
from .pose_buffer import PoseBuffer, PoseBufferConfig, PoseUnavailableError
from .planning import EnergyAwarePlanner, PlannerConfig, RoutePlan
from .surface_inference import TraversableSurfaceModel
from .tiled_mapping import TiledSemanticMap
from .types import Detection
from .visualize import annotate


class SequenceProcessor:
    """Replay timestamped camera detections and odometry into one local map."""

    def __init__(
        self,
        camera: CameraModel,
        *,
        grid_config: GridConfig | None = None,
        planner_config: PlannerConfig | None = None,
        pose_buffer_config: PoseBufferConfig | None = None,
        ground_plane_buffer_config: GroundPlaneBufferConfig | None = None,
        require_ground_plane: bool = False,
        require_traversable_mask: bool = False,
        minimum_litter_traversable_fraction: float = 0.80,
        dynamic_tracker_config: DynamicTrackerConfig | None = None,
        predict_dynamic_obstacles: bool = False,
        detector: Detector | None = None,
        surface_model: TraversableSurfaceModel | None = None,
        class_thresholds: dict[str, float] | None = None,
        min_score: float = 0.35,
        tiled_map: TiledSemanticMap | None = None,
        tiled_source_prefix: str = "sequence",
        tiled_roll_margin_m: float = 5.0,
    ):
        self.camera = camera
        self.grid = SemanticOccupancyGrid(grid_config)
        dynamic_tracker = (
            DynamicObstacleTracker(dynamic_tracker_config)
            if predict_dynamic_obstacles
            else None
        )
        self.pipeline = PerceptionPipeline(
            camera,
            self.grid,
            min_score=min_score,
            class_thresholds={} if class_thresholds is None else dict(class_thresholds),
            dynamic_tracker=dynamic_tracker,
            require_traversable_mask=require_traversable_mask,
            minimum_litter_traversable_fraction=minimum_litter_traversable_fraction,
        )
        self.planner_config = planner_config or PlannerConfig(
            minimum_litter_observations=self.grid.config.litter_confirmation_hits
        )
        if (
            self.planner_config.minimum_litter_observations
            < self.grid.config.litter_confirmation_hits
        ):
            raise ValueError(
                "planner minimum_litter_observations cannot be lower than "
                "mapping litter_confirmation_hits for a timestamped sequence"
            )
        self.pose_buffer_config = pose_buffer_config or PoseBufferConfig()
        self.ground_plane_buffer_config = ground_plane_buffer_config or GroundPlaneBufferConfig()
        self.require_ground_plane = bool(require_ground_plane)
        self.require_traversable_mask = bool(require_traversable_mask)
        self.traversable_surface_evidence: dict | None = None
        self.detector = detector
        self.surface_model = surface_model
        self._surface_model_qualified = False
        self.tiled_map = tiled_map
        self.tiled_source_prefix = str(tiled_source_prefix).strip()
        self.tiled_roll_margin_m = float(tiled_roll_margin_m)
        if self.tiled_map is not None:
            if not self.tiled_source_prefix:
                raise ValueError("tiled_source_prefix must be non-empty")
            if (
                not math.isfinite(self.tiled_roll_margin_m)
                or self.tiled_roll_margin_m <= 0.0
                or 2.0 * self.tiled_roll_margin_m >= min(
                    self.grid.config.width_m, self.grid.config.height_m
                )
            ):
                raise ValueError("tiled roll margin must be positive and smaller than half the local map")
        self.tiled_commits: list[dict] = []
        self._tiled_initialized = False
        self._tiled_dirty = False
        self._tiled_segment_index = 0

    def _replace_grid(self, grid: SemanticOccupancyGrid) -> None:
        self.grid = grid
        self.pipeline.grid = grid

    def _commit_tiled_window(self) -> dict | None:
        if self.tiled_map is None or not self._tiled_dirty:
            return None
        if not np.any(self.grid.observed_mask):
            self._tiled_dirty = False
            return None
        event = self.tiled_map.ingest_local_grid(
            self.grid,
            observed_mask=self.grid.observed_mask,
            source_id=(
                f"{self.tiled_source_prefix}:window-{self._tiled_segment_index:06d}"
            ),
        )
        self._tiled_segment_index += 1
        self._tiled_dirty = False
        self.tiled_commits.append(event)
        return event

    def _extract_tiled_window(self, pose: Pose2D) -> None:
        if self.tiled_map is None:
            return
        window = self.tiled_map.extract_window(
            (pose.x_m, pose.y_m),
            width_m=self.grid.config.width_m,
            height_m=self.grid.config.height_m,
        )
        self._replace_grid(window.grid)
        self._tiled_initialized = True
        self._tiled_dirty = False

    def _ensure_tiled_window(
        self,
        pose: Pose2D,
        *,
        timestamp_s: float,
        elapsed_s: float,
    ) -> float:
        """Ensure pose is in the rolling window; return decay time for pipeline."""
        if self.tiled_map is None:
            return elapsed_s
        if not self._tiled_initialized:
            self.tiled_map.advance_time(timestamp_s)
            self._extract_tiled_window(pose)
            return 0.0
        config = self.grid.config
        margin = self.tiled_roll_margin_m
        inside_safe_core = (
            config.origin_x_m + margin <= pose.x_m
            < config.origin_x_m + config.width_m - margin
            and config.origin_y_m + margin <= pose.y_m
            < config.origin_y_m + config.height_m - margin
        )
        if inside_safe_core:
            return elapsed_s
        # First advance inactive atlas tiles to this frame.  The active local
        # window is newer than its last atlas snapshot, so decay it only by the
        # preceding camera interval before it overwrites that atlas region.
        self.tiled_map.advance_time(timestamp_s)
        self.grid.decay_dynamic(elapsed_s)
        self.grid.clear_dynamic_predictions()
        self.grid.prune_unconfirmed_litter(timestamp_s)
        self.grid.prune_candidate_litter(timestamp_s)
        self._tiled_dirty = True
        self._commit_tiled_window()
        self._extract_tiled_window(pose)
        return 0.0

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _is_sha256(value: Any) -> bool:
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value.lower())
        )

    def _validate_detections(self, detections: list[Detection]) -> None:
        for index, detection in enumerate(detections):
            values = (detection.score, *detection.bbox_xyxy)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"detection {index} contains non-finite values")
            if not 0.0 <= detection.score <= 1.0:
                raise ValueError(f"detection {index} score must be in [0, 1]")
            x1, y1, x2, y2 = detection.bbox_xyxy
            if not (0.0 <= x1 < x2 <= self.camera.width and 0.0 <= y1 < y2 <= self.camera.height):
                raise ValueError(
                    f"detection {index} bbox is outside the calibrated camera image"
                )
            for point in detection.polygon:
                if len(point) != 2 or not all(math.isfinite(value) for value in point):
                    raise ValueError(f"detection {index} polygon contains invalid points")
                if not (0.0 <= point[0] <= self.camera.width and 0.0 <= point[1] <= self.camera.height):
                    raise ValueError(
                        f"detection {index} polygon is outside the calibrated camera image"
                    )

    def _load_frame_detections(
        self,
        frame: dict[str, Any],
        manifest_file: Path,
        detections_output: Path,
        frame_index: int,
    ) -> tuple[list[Detection], dict[str, Any], Path | None]:
        image_path = None
        image_sha256 = None
        if frame.get("image"):
            image_path = (manifest_file.parent / str(frame["image"])).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            try:
                from PIL import Image

                with Image.open(image_path) as image:
                    actual_size = image.size
            except (OSError, ValueError) as error:
                raise ValueError(f"cannot read sequence image: {image_path}") from error
            expected_size = (self.camera.width, self.camera.height)
            if actual_size != expected_size:
                raise ValueError(
                    f"sequence image size {actual_size} does not match calibrated camera {expected_size}"
                )
            image_sha256 = self._sha256(image_path)

        started = time.perf_counter()
        source_file = None
        if "detections" in frame:
            raw_detections = frame["detections"]
            source_kind = "inline"
        elif "detections_file" in frame:
            source_file = (manifest_file.parent / str(frame["detections_file"])).resolve()
            if not source_file.is_file():
                raise FileNotFoundError(source_file)
            raw_detections = json.loads(source_file.read_text(encoding="utf-8"))
            source_kind = "file"
        elif self.detector is not None:
            if image_path is None:
                raise ValueError("model inference requires an image on every camera frame")
            raw_detections = [item.to_dict() for item in self.detector.predict(str(image_path))]
            source_kind = "model"
        else:
            raise ValueError(
                "every camera frame requires detections, detections_file, or an image with a configured detector"
            )
        runtime_ms = (time.perf_counter() - started) * 1000.0
        if not isinstance(raw_detections, list):
            raise ValueError("frame detections must be a list")
        detections = [Detection.from_dict(item) for item in raw_detections]
        self._validate_detections(detections)

        snapshot = detections_output / f"{frame_index:06d}.json"
        snapshot.write_text(
            json.dumps([item.to_dict() for item in detections], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        provenance = {
            "kind": source_kind,
            "count": len(detections),
            "labels": dict(sorted(Counter(item.label for item in detections).items())),
            "runtime_ms": runtime_ms if source_kind == "model" else None,
            "image": None if image_path is None else str(image_path),
            "image_sha256": image_sha256,
            "source_file": None if source_file is None else str(source_file),
            "source_file_sha256": None if source_file is None else self._sha256(source_file),
            "snapshot": str(snapshot.resolve()),
            "snapshot_sha256": self._sha256(snapshot),
        }
        return detections, provenance, image_path

    def _load_traversable_mask(
        self,
        frame: dict[str, Any],
        manifest_file: Path,
        image_path: Path | None,
        generated_output: Path,
        frame_index: int,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        raw_path = frame.get("traversable_mask")
        if raw_path is None:
            if self.surface_model is not None:
                if image_path is None:
                    raise ValueError(
                        "development surface model inference requires an image on every camera frame"
                    )
                prediction = self.surface_model.predict(str(image_path))
                binary = np.asarray(prediction.mask)
                if binary.shape != (self.camera.height, self.camera.width):
                    raise ValueError(
                        "surface model mask does not match the calibrated camera image"
                    )
                if binary.dtype != np.bool_:
                    raise ValueError("surface model must return a boolean mask")
                generated_output.mkdir(parents=True, exist_ok=True)
                mask_path = generated_output / f"{frame_index:06d}.png"
                from PIL import Image

                Image.fromarray(binary.astype(np.uint8) * 255, mode="L").save(mask_path)
                actual_sha256 = self._sha256(mask_path)
                positive_pixels = int(np.count_nonzero(binary))
                provenance = dict(prediction.provenance)
                provenance.update({
                    "valid": True,
                    "required": self.require_traversable_mask,
                    "qualified_for_target_vehicle": self._surface_model_qualified,
                    "path": str(mask_path.resolve()),
                    "sha256": actual_sha256,
                    "expected_sha256": None,
                    "mode": "L",
                    "size": [self.camera.width, self.camera.height],
                    "positive_pixels": positive_pixels,
                    "positive_fraction": positive_pixels / binary.size,
                })
                return binary, provenance
            if self.require_traversable_mask:
                raise ValueError("every target-vehicle frame requires traversable_mask")
            return None, {
                "valid": False,
                "required": False,
                "error": "not provided",
                "path": None,
                "sha256": None,
            }
        mask_path = (manifest_file.parent / str(raw_path)).resolve()
        if not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        if mask_path.suffix.lower() != ".png":
            raise ValueError("traversable mask must be a lossless PNG")
        try:
            from PIL import Image

            with Image.open(mask_path) as image:
                mode = image.mode
                size = image.size
                if mode not in {"1", "L"}:
                    raise ValueError("traversable mask PNG must use 1-bit or grayscale mode")
                values = np.asarray(image.convert("L"), dtype=np.uint8)
        except (OSError, ValueError) as error:
            if isinstance(error, ValueError):
                raise
            raise ValueError(f"cannot read traversable mask: {mask_path}") from error
        expected_size = (self.camera.width, self.camera.height)
        if size != expected_size:
            raise ValueError(
                f"traversable mask size {size} does not match calibrated camera {expected_size}"
            )
        unique = np.unique(values)
        if not np.all(np.isin(unique, (0, 255))):
            raise ValueError("traversable mask PNG must contain only 0 and 255")
        actual_sha256 = self._sha256(mask_path)
        expected_sha256 = frame.get("traversable_mask_sha256")
        if expected_sha256 is not None:
            if not self._is_sha256(expected_sha256):
                raise ValueError("traversable_mask_sha256 must be a 64-character digest")
            if expected_sha256.lower() != actual_sha256:
                raise ValueError("traversable mask SHA-256 does not match manifest")
        elif self.require_traversable_mask:
            raise ValueError(
                "every target-vehicle traversable_mask requires traversable_mask_sha256"
            )
        binary = values.astype(bool)
        positive_pixels = int(np.count_nonzero(binary))
        return binary, {
            "kind": "manifest_mask",
            "valid": True,
            "required": self.require_traversable_mask,
            "error": None,
            "path": str(mask_path),
            "sha256": actual_sha256,
            "expected_sha256": expected_sha256,
            "mode": mode,
            "size": list(size),
            "positive_pixels": positive_pixels,
            "positive_fraction": positive_pixels / binary.size,
        }

    def _load_traversable_surface_evidence(
        self,
        manifest: Any,
        manifest_file: Path,
    ) -> dict | None:
        if not self.require_traversable_mask:
            return None
        if not isinstance(manifest, dict):
            raise ValueError(
                "target-vehicle traversable masks require a synchronized object manifest"
            )
        reference = manifest.get("traversable_surface_evidence")
        if not isinstance(reference, dict):
            raise ValueError(
                "target-vehicle manifest requires traversable_surface_evidence"
            )
        raw_path = reference.get("path")
        expected_sha256 = reference.get("sha256")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError("traversable_surface_evidence requires path")
        if not self._is_sha256(expected_sha256):
            raise ValueError("traversable_surface_evidence requires a 64-character sha256")
        evidence_path = (manifest_file.parent / raw_path).resolve()
        if not evidence_path.is_file():
            raise FileNotFoundError(evidence_path)
        actual_sha256 = self._sha256(evidence_path)
        if actual_sha256 != expected_sha256.lower():
            raise ValueError("traversable surface evidence SHA-256 does not match manifest")
        payload = json.loads(evidence_path.read_text(encoding="utf-8"))
        schema = payload.get("schema") if isinstance(payload, dict) else None
        fingerprint = payload.get("dataset_fingerprint_sha256") if isinstance(payload, dict) else None
        if not (
            isinstance(payload, dict)
            and payload.get("qualified") is True
            and payload.get("evidence_scope") == "target_vehicle"
            and self._is_sha256(fingerprint)
        ):
            raise ValueError(
                "traversable surface evidence is not qualified for target_vehicle"
            )
        if schema == "sanitation-traversable-surface-test-evaluation/1":
            source_method = "semantic_model_frozen_test"
            constraints = payload.get("checks")
            required_checks = {
                "traversable_iou",
                "nontraversable_recall",
                "minimum_test_frames",
                "minimum_test_capture_groups",
            }
            if not (
                isinstance(payload.get("test_frames"), int)
                and payload["test_frames"] > 0
                and isinstance(payload.get("test_capture_groups"), int)
                and payload["test_capture_groups"] > 0
                and isinstance(constraints, dict)
                and set(constraints) == required_checks
                and all(value is True for value in constraints.values())
                and isinstance(payload.get("inputs_sha256"), dict)
                and all(
                    self._is_sha256(payload["inputs_sha256"].get(name))
                    for name in (
                        "capture_manifest", "group_splits", "validation_evidence",
                        "test_annotations", "test_predictions",
                    )
                )
            ):
                raise ValueError(
                    "semantic traversable surface frozen-test evidence is incomplete"
                )
            support_frames = payload["test_frames"]
            support_groups = payload["test_capture_groups"]
        elif (
            schema == "sanitation-traversable-surface-evidence/1"
            and payload.get("source_method") == "lidar_surface_validation"
        ):
            source_method = "lidar_surface_validation"
            constraints = payload.get("constraints_met")
            if not (
                isinstance(payload.get("validation_frames"), int)
                and payload["validation_frames"] > 0
                and isinstance(constraints, dict)
                and set(constraints) == {"traversable_iou", "nontraversable_recall"}
                and all(value is True for value in constraints.values())
            ):
                raise ValueError(
                    "lidar traversable surface validation evidence is incomplete"
                )
            support_frames = payload["validation_frames"]
            support_groups = None
        elif (
            schema == "sanitation-traversable-surface-evidence/1"
            and payload.get("source_method") == "semantic_model_validation"
        ):
            raise ValueError(
                "validation-only semantic surface evidence cannot authorize target_vehicle; "
                "a qualified frozen-test evaluation is required"
            )
        else:
            raise ValueError(
                "traversable surface evidence schema/method is not supported for target_vehicle"
            )
        if source_method == "semantic_model_frozen_test":
            model = payload.get("model_provenance")
            frozen_threshold = payload.get("frozen_threshold")
            metrics = payload.get("metrics")
            requirements = payload.get("requirements")
            metric_iou = metrics.get("iou") if isinstance(metrics, dict) else None
            metric_nontraversable = (
                metrics.get("nontraversable_recall")
                if isinstance(metrics, dict) else None
            )
            minimum_iou = (
                requirements.get("minimum_traversable_iou")
                if isinstance(requirements, dict) else None
            )
            minimum_nontraversable = (
                requirements.get("minimum_nontraversable_recall")
                if isinstance(requirements, dict) else None
            )
            if not (
                isinstance(model, dict)
                and isinstance(model.get("path"), str)
                and bool(model["path"])
                and self._is_sha256(model.get("sha256"))
                and model.get("runtime_backend") == "s100p-hbm"
                and isinstance(frozen_threshold, (int, float))
                and 0.0 < float(frozen_threshold) < 1.0
                and isinstance(metrics, dict)
                and math.isclose(
                    float(metrics.get("threshold", math.nan)),
                    float(frozen_threshold), rel_tol=0.0, abs_tol=1e-12,
                )
                and all(
                    isinstance(value, (int, float))
                    and math.isfinite(float(value))
                    and 0.0 <= float(value) <= 1.0
                    for value in (
                        metric_iou, metric_nontraversable,
                        minimum_iou, minimum_nontraversable,
                    )
                )
                and float(metric_iou) >= float(minimum_iou)
                and float(metric_nontraversable) >= float(minimum_nontraversable)
            ):
                raise ValueError(
                    "semantic traversable surface test evidence requires consistent qualified metrics, frozen threshold and S100P HBM provenance"
                )
            model_path = (evidence_path.parent / model["path"]).resolve()
            if not model_path.is_file():
                raise FileNotFoundError(model_path)
            if self._sha256(model_path) != model["sha256"].lower():
                raise ValueError(
                    "semantic traversable surface model SHA-256 does not match evidence"
                )
            model_provenance = {
                **model,
                "path": str(model_path),
                "sha256": model["sha256"].lower(),
            }
        else:
            model_provenance = None
            frozen_threshold = None
        return {
            "path": str(evidence_path),
            "sha256": actual_sha256,
            "schema": payload["schema"],
            "qualified": True,
            "evidence_scope": "target_vehicle",
            "source_method": source_method,
            "support_frames": support_frames,
            "support_capture_groups": support_groups,
            "dataset_fingerprint_sha256": fingerprint,
            "constraints_met": constraints,
            "model_provenance": model_provenance,
            "frozen_threshold": frozen_threshold,
            "metrics": payload.get("metrics"),
            "requirements": payload.get("requirements"),
        }

    @staticmethod
    def _pose(value: dict) -> Pose2D:
        pose = Pose2D(
            x_m=float(value.get("x_m", 0.0)),
            y_m=float(value.get("y_m", 0.0)),
            yaw_deg=float(value.get("yaw_deg", 0.0)),
        )
        if not all(math.isfinite(value) for value in (pose.x_m, pose.y_m, pose.yaw_deg)):
            raise ValueError("pose values must be finite")
        return pose

    def process_manifest(self, manifest_path: str, output_dir: str, *, create_plan: bool = True) -> tuple[list[dict], RoutePlan | None]:
        manifest_file = Path(manifest_path).resolve()
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        self.traversable_surface_evidence = self._load_traversable_surface_evidence(
            manifest, manifest_file
        )
        self._surface_model_qualified = False
        if self.require_traversable_mask and self.surface_model is not None:
            evidence = self.traversable_surface_evidence
            model = None if evidence is None else evidence.get("model_provenance")
            current_contract = self.surface_model.runtime_contract()
            serialized_contract = json.dumps(
                current_contract,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            current_contract_sha256 = hashlib.sha256(serialized_contract).hexdigest()
            expected_contract = model.get("runtime_contract") if isinstance(model, dict) else None
            expected_contract_sha256 = (
                model.get("runtime_contract_sha256") if isinstance(model, dict) else None
            )
            if not (
                evidence is not None
                and evidence.get("source_method") == "semantic_model_frozen_test"
                and isinstance(model, dict)
                and model.get("runtime_backend") == "s100p-hbm"
                and getattr(self.surface_model, "runtime_backend", None) == "s100p-hbm"
                and model.get("sha256") == getattr(self.surface_model, "model_sha256", None)
                and isinstance(expected_contract, dict)
                and expected_contract.get("schema")
                    == "sanitation-s100p-hbm-runtime-contract/1"
                and self._is_sha256(expected_contract_sha256)
                and hashlib.sha256(json.dumps(
                    expected_contract,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")).hexdigest() == expected_contract_sha256
                and expected_contract_sha256 == current_contract_sha256
                and expected_contract == current_contract
                and math.isclose(
                    float(evidence.get("frozen_threshold")),
                    float(getattr(self.surface_model, "threshold", math.nan)),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    "target-vehicle online surface model does not match frozen-test-qualified HBM provenance"
                )
            self._surface_model_qualified = True
        external_poses: PoseBuffer | None = None
        external_planes: GroundPlaneBuffer | None = None
        if isinstance(manifest, list):
            frames = manifest
        elif isinstance(manifest, dict):
            frames = manifest.get("frames")
            pose_rows = manifest.get("pose_samples")
            if not isinstance(frames, list) or not isinstance(pose_rows, list) or not pose_rows:
                raise ValueError("synchronized manifest requires non-empty frames and pose_samples lists")
            external_poses = PoseBuffer(self.pose_buffer_config)
            for row in pose_rows:
                if "timestamp_s" not in row:
                    raise ValueError("every pose sample requires timestamp_s")
                external_poses.add(float(row["timestamp_s"]), self._pose(row.get("pose", row)))
            plane_rows = manifest.get("ground_plane_samples")
            if plane_rows is not None:
                if not isinstance(plane_rows, list) or not plane_rows:
                    raise ValueError("ground_plane_samples must be a non-empty list when provided")
                external_planes = GroundPlaneBuffer(self.ground_plane_buffer_config)
                for row in plane_rows:
                    if "timestamp_s" not in row:
                        raise ValueError("every ground-plane sample requires timestamp_s")
                    external_planes.add(
                        float(row["timestamp_s"]),
                        GroundPlane.from_dict(row.get("ground_plane", row)),
                    )
        else:
            raise ValueError("sequence manifest must be a list or synchronized object")
        if not frames:
            raise ValueError("sequence manifest frames must be non-empty")
        output = Path(output_dir)
        frame_output = output / "frames"
        frame_output.mkdir(parents=True, exist_ok=True)
        detections_output = output / "detections"
        detections_output.mkdir(parents=True, exist_ok=True)
        surface_output = output / "surface_masks"
        records = []
        inline_poses = PoseBuffer(self.pose_buffer_config)
        inline_planes = GroundPlaneBuffer(self.ground_plane_buffer_config)
        last_pose: Pose2D | None = None
        last_timestamp = None
        for index, frame in enumerate(frames):
            if "timestamp_s" not in frame:
                raise ValueError("every camera frame requires timestamp_s")
            timestamp = float(frame["timestamp_s"])
            if not math.isfinite(timestamp) or timestamp < 0.0:
                raise ValueError("camera timestamps must be nonnegative and finite")
            if last_timestamp is not None and timestamp <= last_timestamp:
                raise ValueError("timestamps must be strictly increasing")
            elapsed_s = 0.0 if last_timestamp is None else timestamp - last_timestamp
            last_timestamp = timestamp
            detections, detection_provenance, image_path = self._load_frame_detections(
                frame, manifest_file, detections_output, index
            )
            traversable_mask, traversable_provenance = self._load_traversable_mask(
                frame, manifest_file, image_path, surface_output, index
            )
            lookup = None
            pose_error = None
            if "pose" in frame:
                inline_poses.add(timestamp, self._pose(frame["pose"]))
                lookup = inline_poses.lookup(timestamp)
                pose = lookup.pose
                sync_method = "inline_exact"
            elif external_poses is not None:
                try:
                    lookup = external_poses.lookup(timestamp)
                    pose = lookup.pose
                    sync_method = lookup.method
                except PoseUnavailableError as error:
                    pose = None
                    sync_method = "unavailable"
                    pose_error = str(error)
            else:
                raise ValueError(
                    "camera frames require inline pose or a top-level pose_samples stream"
                )
            plane_lookup = None
            plane_error = None
            if "ground_plane" in frame:
                inline_planes.add(timestamp, GroundPlane.from_dict(frame["ground_plane"]))
                plane_lookup = inline_planes.lookup(timestamp)
                ground_plane = plane_lookup.plane
                plane_sync_method = "inline_exact"
            elif external_planes is not None:
                try:
                    plane_lookup = external_planes.lookup(timestamp)
                    ground_plane = plane_lookup.plane
                    plane_sync_method = plane_lookup.method
                except GroundPlaneUnavailableError as error:
                    ground_plane = None
                    plane_sync_method = "unavailable"
                    plane_error = str(error)
            elif self.require_ground_plane:
                ground_plane = None
                plane_sync_method = "unavailable"
                plane_error = "ground-plane evidence is required but missing"
            else:
                ground_plane = GroundPlane()
                plane_sync_method = "legacy_flat"
            self.pipeline.last_surface_rejections = []
            if pose is None or ground_plane is None:
                self.grid.decay_dynamic(elapsed_s)
                self.grid.prune_unconfirmed_litter(timestamp)
                self.grid.prune_candidate_litter(timestamp)
                if self._tiled_initialized:
                    self._tiled_dirty = True
                projected = []
            else:
                mapping_elapsed_s = self._ensure_tiled_window(
                    pose,
                    timestamp_s=timestamp,
                    elapsed_s=elapsed_s,
                )
                last_pose = pose
                projected = self.pipeline.process(
                    detections,
                    pose,
                    elapsed_s=mapping_elapsed_s,
                    ground_plane=ground_plane,
                    timestamp_s=timestamp,
                    traversable_image_mask=traversable_mask,
                )
                if self.tiled_map is not None:
                    self._tiled_dirty = True
            record = {
                "frame_index": index,
                "timestamp_s": timestamp,
                "pose": None if pose is None else {
                    "x_m": pose.x_m, "y_m": pose.y_m, "yaw_deg": pose.yaw_deg,
                },
                "pose_sync": {
                    "valid": pose is not None,
                    "method": sync_method,
                    "error": pose_error,
                    "bracket_gap_s": None if lookup is None else lookup.bracket_gap_s,
                    "extrapolation_s": None if lookup is None else lookup.extrapolation_s,
                },
                "ground_plane_sync": {
                    "valid": ground_plane is not None,
                    "method": plane_sync_method,
                    "error": plane_error,
                    "bracket_gap_s": None if plane_lookup is None else plane_lookup.bracket_gap_s,
                    "extrapolation_s": None if plane_lookup is None else plane_lookup.extrapolation_s,
                    "plane": None if ground_plane is None else ground_plane.to_dict(),
                },
                "detections": detection_provenance,
                "traversable_surface": traversable_provenance,
                "accepted": projected,
                "surface_rejected": list(self.pipeline.last_surface_rejections),
                "dynamic_tracking": self.pipeline.last_dynamic_tracker_update,
                "tiled_map": None if self.tiled_map is None else {
                    "lineage_id": self.tiled_map.lineage_id,
                    "revision": self.tiled_map.revision,
                    "active_window_origin_xy_m": [
                        self.grid.config.origin_x_m,
                        self.grid.config.origin_y_m,
                    ],
                    "committed_windows": len(self.tiled_commits),
                },
            }
            records.append(record)
            if image_path is not None:
                annotate(
                    str(image_path),
                    str(frame_output / f"{index:06d}.png"),
                    detections,
                    projected,
                    self.pipeline.last_surface_rejections,
                )
        output.mkdir(parents=True, exist_ok=True)
        if self.tiled_map is not None and last_pose is not None:
            self.tiled_map.advance_time(float(last_timestamp))
            self._commit_tiled_window()
            self._extract_tiled_window(last_pose)
        self.grid.save(str(output / "grid.npz"))
        self.grid.render(str(output / "occupancy.png"))
        (output / "sequence_results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        route = None
        if create_plan:
            planner = EnergyAwarePlanner(self.grid, self.planner_config)
            final_record = records[-1]
            if last_pose is None or not (
                final_record["pose_sync"]["valid"]
                and final_record["ground_plane_sync"]["valid"]
            ):
                raise ValueError(
                    "cannot plan because the latest camera frame lacks synchronized pose or ground-plane evidence"
                )
            route = planner.plan(last_pose)
            (output / "plan.json").write_text(json.dumps(route.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            planner.render_plan(route, str(output / "planned_map.png"))
        return records, route
