from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


RECTIFICATION_PROTOCOL = "cleaner.camera-rectification/1.0"
SUPPORTED_LENS_MODELS = frozenset({"brown_conrady", "opencv_fisheye"})


def _exact_fields(value: Any, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} fields are incomplete or unknown")
    return value


def _size(value: Any, label: str) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in value)
    ):
        raise ValueError(f"{label} must be [positive_width, positive_height]")
    return int(value[0]), int(value[1])


def _matrix3(value: Any, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3, 3) or not np.all(np.isfinite(result)):
        raise ValueError(f"{label} must be a finite 3x3 matrix")
    return result


@dataclass(frozen=True)
class RectificationCalibration:
    camera_id: str
    lens_model: str
    source_size: tuple[int, int]
    rectified_size: tuple[int, int]
    camera_matrix: np.ndarray
    distortion_coefficients: np.ndarray
    rectified_camera_matrix: np.ndarray
    rectification_rotation: np.ndarray
    calibration_source: str
    calibration_dataset_sha256: str
    calibration_images: int
    independent_validation_views: int
    training_rms_px: float
    validation_mean_px: float
    validation_p95_px: float
    validation_max_px: float
    image_coverage_x: float
    image_coverage_y: float
    qualification_passed: bool
    reviewer: str
    source_sha256: str

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        require_qualified: bool = True,
        maximum_training_rms_px: float = 1.0,
        maximum_validation_p95_px: float = 1.5,
        maximum_validation_max_px: float = 3.0,
        minimum_calibration_images: int = 15,
        minimum_validation_views: int = 5,
        minimum_axis_coverage: float = 0.65,
    ) -> "RectificationCalibration":
        source = Path(path).resolve()
        raw = source.read_bytes()
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("rectification calibration is not valid UTF-8 JSON") from exc
        payload = _exact_fields(
            payload,
            {
                "protocol", "camera_id", "lens_model", "source_image_size",
                "rectified_image_size", "camera_matrix", "distortion_coefficients",
                "rectified_camera_matrix", "rectification_rotation", "calibration",
                "qualification",
            },
            "rectification calibration",
        )
        if payload["protocol"] != RECTIFICATION_PROTOCOL:
            raise ValueError("unsupported rectification calibration protocol")
        camera_id = str(payload["camera_id"]).strip()
        if not camera_id:
            raise ValueError("rectification camera_id must be non-empty")
        lens_model = str(payload["lens_model"])
        if lens_model not in SUPPORTED_LENS_MODELS:
            raise ValueError("unsupported rectification lens model")
        camera_matrix = _matrix3(payload["camera_matrix"], "camera_matrix")
        rectified_matrix = _matrix3(
            payload["rectified_camera_matrix"], "rectified_camera_matrix",
        )
        rectification_rotation = _matrix3(
            payload["rectification_rotation"], "rectification_rotation",
        )
        if not np.allclose(rectification_rotation.T @ rectification_rotation, np.eye(3), atol=1e-5):
            raise ValueError("rectification_rotation must be orthonormal")
        if not math.isclose(float(np.linalg.det(rectification_rotation)), 1.0, abs_tol=1e-5):
            raise ValueError("rectification_rotation determinant must be +1")
        distortion = np.asarray(payload["distortion_coefficients"], dtype=np.float64)
        if distortion.ndim != 1 or not np.all(np.isfinite(distortion)):
            raise ValueError("distortion_coefficients must be a finite flat array")
        expected_lengths = {4} if lens_model == "opencv_fisheye" else {4, 5, 8, 12, 14}
        if len(distortion) not in expected_lengths:
            raise ValueError("distortion coefficient count does not match lens model")
        for matrix, label in (
            (camera_matrix, "camera_matrix"),
            (rectified_matrix, "rectified_camera_matrix"),
        ):
            if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
                raise ValueError(f"{label} focal lengths must be positive")
            if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-9):
                raise ValueError(f"{label} bottom row must be [0, 0, 1]")

        calibration = _exact_fields(
            payload["calibration"],
            {
                "source", "dataset_sha256", "calibration_images",
                "independent_validation_views", "training_rms_px",
                "validation_mean_px", "validation_p95_px", "validation_max_px",
                "image_coverage_x", "image_coverage_y",
            },
            "rectification calibration evidence",
        )
        qualification = _exact_fields(
            payload["qualification"], {"passed", "reviewer"},
            "rectification qualification",
        )
        if type(qualification["passed"]) is not bool:
            raise ValueError("rectification qualification passed must be boolean")
        result = cls(
            camera_id=camera_id,
            lens_model=lens_model,
            source_size=_size(payload["source_image_size"], "source_image_size"),
            rectified_size=_size(payload["rectified_image_size"], "rectified_image_size"),
            camera_matrix=camera_matrix,
            distortion_coefficients=distortion,
            rectified_camera_matrix=rectified_matrix,
            rectification_rotation=rectification_rotation,
            calibration_source=str(calibration["source"]).strip(),
            calibration_dataset_sha256=str(calibration["dataset_sha256"]),
            calibration_images=calibration["calibration_images"],
            independent_validation_views=calibration["independent_validation_views"],
            training_rms_px=float(calibration["training_rms_px"]),
            validation_mean_px=float(calibration["validation_mean_px"]),
            validation_p95_px=float(calibration["validation_p95_px"]),
            validation_max_px=float(calibration["validation_max_px"]),
            image_coverage_x=float(calibration["image_coverage_x"]),
            image_coverage_y=float(calibration["image_coverage_y"]),
            qualification_passed=qualification["passed"],
            reviewer=str(qualification["reviewer"]).strip(),
            source_sha256=hashlib.sha256(raw).hexdigest(),
        )
        result.validate(
            require_qualified=require_qualified,
            maximum_training_rms_px=maximum_training_rms_px,
            maximum_validation_p95_px=maximum_validation_p95_px,
            maximum_validation_max_px=maximum_validation_max_px,
            minimum_calibration_images=minimum_calibration_images,
            minimum_validation_views=minimum_validation_views,
            minimum_axis_coverage=minimum_axis_coverage,
        )
        return result

    def validate(
        self,
        *,
        require_qualified: bool = True,
        maximum_training_rms_px: float = 1.0,
        maximum_validation_p95_px: float = 1.5,
        maximum_validation_max_px: float = 3.0,
        minimum_calibration_images: int = 15,
        minimum_validation_views: int = 5,
        minimum_axis_coverage: float = 0.65,
    ) -> None:
        if not self.camera_id.strip():
            raise ValueError("rectification camera_id must be non-empty")
        if self.lens_model not in SUPPORTED_LENS_MODELS:
            raise ValueError("unsupported rectification lens model")
        for value, label in (
            (self.source_size, "source_size"),
            (self.rectified_size, "rectified_size"),
        ):
            if (
                not isinstance(value, tuple)
                or len(value) != 2
                or any(not isinstance(item, int) or isinstance(item, bool) or item <= 0 for item in value)
            ):
                raise ValueError(f"rectification {label} must contain two positive integers")
        for matrix, label in (
            (self.camera_matrix, "camera_matrix"),
            (self.rectified_camera_matrix, "rectified_camera_matrix"),
        ):
            if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
                raise ValueError(f"{label} must be a finite 3x3 matrix")
            if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
                raise ValueError(f"{label} focal lengths must be positive")
            if not np.allclose(matrix[2], [0.0, 0.0, 1.0], atol=1e-9):
                raise ValueError(f"{label} bottom row must be [0, 0, 1]")
        if (
            self.rectification_rotation.shape != (3, 3)
            or not np.all(np.isfinite(self.rectification_rotation))
            or not np.allclose(
                self.rectification_rotation.T @ self.rectification_rotation,
                np.eye(3),
                atol=1e-5,
            )
            or not math.isclose(
                float(np.linalg.det(self.rectification_rotation)), 1.0, abs_tol=1e-5,
            )
        ):
            raise ValueError("rectification_rotation must be a proper orthonormal matrix")
        expected_lengths = {4} if self.lens_model == "opencv_fisheye" else {4, 5, 8, 12, 14}
        if (
            self.distortion_coefficients.ndim != 1
            or len(self.distortion_coefficients) not in expected_lengths
            or not np.all(np.isfinite(self.distortion_coefficients))
        ):
            raise ValueError("distortion coefficients do not match lens model")
        if not self.calibration_source:
            raise ValueError("rectification calibration source must be non-empty")
        if len(self.calibration_dataset_sha256) != 64 or any(
            item not in "0123456789abcdef" for item in self.calibration_dataset_sha256
        ):
            raise ValueError("rectification dataset requires a lowercase SHA-256")
        for value, label, minimum in (
            (self.calibration_images, "calibration images", minimum_calibration_images),
            (self.independent_validation_views, "validation views", minimum_validation_views),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"rectification has too few {label}")
        errors = (
            self.training_rms_px, self.validation_mean_px,
            self.validation_p95_px, self.validation_max_px,
        )
        if any(not math.isfinite(item) or item < 0.0 for item in errors):
            raise ValueError("rectification errors must be finite and nonnegative")
        if not self.validation_mean_px <= self.validation_p95_px <= self.validation_max_px:
            raise ValueError("rectification validation error statistics are inconsistent")
        if self.training_rms_px > maximum_training_rms_px:
            raise ValueError("rectification training RMS exceeds policy")
        if self.validation_p95_px > maximum_validation_p95_px:
            raise ValueError("rectification validation P95 exceeds policy")
        if self.validation_max_px > maximum_validation_max_px:
            raise ValueError("rectification validation maximum exceeds policy")
        if any(
            not math.isfinite(item) or not minimum_axis_coverage <= item <= 1.0
            for item in (self.image_coverage_x, self.image_coverage_y)
        ):
            raise ValueError("rectification calibration image coverage is insufficient")
        if require_qualified and not self.qualification_passed:
            raise ValueError("rectification calibration is not qualified")
        if self.qualification_passed and not self.reviewer:
            raise ValueError("qualified rectification calibration requires a reviewer")


class FrameRectifier:
    """Precompute maps once, then rectify exact-size native BGR/gray frames."""

    def __init__(self, calibration: RectificationCalibration) -> None:
        calibration.validate()
        try:
            import cv2
        except ImportError as exc:  # pragma: no cover - board packaging failure path
            raise RuntimeError("OpenCV is required for camera rectification") from exc
        self.calibration = calibration
        self._cv2 = cv2
        source_size = tuple(calibration.source_size)
        output_size = tuple(calibration.rectified_size)
        if calibration.lens_model == "opencv_fisheye":
            self._map1, self._map2 = cv2.fisheye.initUndistortRectifyMap(
                calibration.camera_matrix,
                calibration.distortion_coefficients.reshape(4, 1),
                calibration.rectification_rotation,
                calibration.rectified_camera_matrix,
                output_size,
                cv2.CV_16SC2,
            )
        else:
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                calibration.camera_matrix,
                calibration.distortion_coefficients,
                calibration.rectification_rotation,
                calibration.rectified_camera_matrix,
                output_size,
                cv2.CV_16SC2,
            )
        if source_size[0] <= 0 or source_size[1] <= 0:  # defensive; loader already checks
            raise ValueError("invalid rectification source size")

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        if not isinstance(frame, np.ndarray) or frame.ndim not in {2, 3}:
            raise ValueError("camera frame must be a 2D or 3D numpy array")
        expected_width, expected_height = self.calibration.source_size
        if frame.shape[1] != expected_width or frame.shape[0] != expected_height:
            raise ValueError("camera frame resolution does not match rectification calibration")
        if frame.ndim == 3 and frame.shape[2] not in {1, 3, 4}:
            raise ValueError("camera frame channel count is unsupported")
        return self._cv2.remap(
            frame, self._map1, self._map2,
            interpolation=self._cv2.INTER_LINEAR,
            borderMode=self._cv2.BORDER_CONSTANT,
        )
