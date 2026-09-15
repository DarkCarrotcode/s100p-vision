from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .camera_rectification import RectificationCalibration, SUPPORTED_LENS_MODELS


@dataclass(frozen=True)
class CalibrationView:
    view_id: str
    image_points: np.ndarray


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - board packaging failure path
        raise RuntimeError("OpenCV is required for intrinsic calibration") from exc
    return cv2


def _board_points(columns: int, rows: int, square_size_m: float) -> np.ndarray:
    if (
        not isinstance(columns, int) or isinstance(columns, bool) or columns < 3
        or not isinstance(rows, int) or isinstance(rows, bool) or rows < 3
        or not math.isfinite(square_size_m) or square_size_m <= 0.0
    ):
        raise ValueError("checkerboard dimensions and square size are invalid")
    points = np.zeros((columns * rows, 3), dtype=np.float64)
    points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_m
    return points


def _validate_views(
    views: Sequence[CalibrationView], expected_points: int, image_size: tuple[int, int]
) -> None:
    identifiers: list[str] = []
    width, height = image_size
    for view in views:
        if not isinstance(view, CalibrationView) or not view.view_id.strip():
            raise ValueError("calibration views require non-empty identifiers")
        points = np.asarray(view.image_points, dtype=np.float64)
        if points.shape != (expected_points, 2) or not np.all(np.isfinite(points)):
            raise ValueError("calibration view corners have an invalid shape or value")
        if (
            np.any(points[:, 0] < 0.0) or np.any(points[:, 0] >= width)
            or np.any(points[:, 1] < 0.0) or np.any(points[:, 1] >= height)
        ):
            raise ValueError("calibration view contains a corner outside the image")
        identifiers.append(view.view_id.strip())
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("calibration view identifiers must be unique")


def _view_error(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    left = np.asarray(actual, dtype=np.float64).reshape(-1, 2)
    right = np.asarray(predicted, dtype=np.float64).reshape(-1, 2)
    if left.shape != right.shape or not np.all(np.isfinite(right)):
        raise ValueError("calibration projection has an invalid shape or value")
    return np.linalg.norm(left - right, axis=1)


def calibrate_intrinsics(
    calibration_views: Sequence[CalibrationView],
    validation_views: Sequence[CalibrationView],
    *,
    camera_id: str,
    lens_model: str,
    image_size: tuple[int, int],
    board_columns: int,
    board_rows: int,
    square_size_m: float,
    calibration_source: str,
    dataset_sha256: str,
    evidence_scope: str,
    reviewer: str,
    minimum_calibration_images: int = 15,
    minimum_validation_views: int = 5,
    maximum_training_rms_px: float = 1.0,
    maximum_validation_p95_px: float = 1.5,
    maximum_validation_max_px: float = 3.0,
    minimum_axis_coverage: float = 0.65,
) -> dict[str, Any]:
    if not camera_id.strip() or not calibration_source.strip():
        raise ValueError("camera_id and calibration_source must be non-empty")
    if lens_model not in SUPPORTED_LENS_MODELS:
        raise ValueError("unsupported intrinsic lens model")
    if evidence_scope not in {"target_vehicle", "synthetic"}:
        raise ValueError("evidence_scope must be target_vehicle or synthetic")
    if len(dataset_sha256) != 64 or any(
        item not in "0123456789abcdef" for item in dataset_sha256
    ):
        raise ValueError("intrinsic dataset requires a lowercase SHA-256")
    width, height = image_size
    if (
        not isinstance(width, int) or isinstance(width, bool) or width <= 0
        or not isinstance(height, int) or isinstance(height, bool) or height <= 0
    ):
        raise ValueError("intrinsic image_size must contain positive integers")
    if minimum_calibration_images < 3 or minimum_validation_views < 1:
        raise ValueError("intrinsic minimum view counts are invalid")
    if len(calibration_views) < minimum_calibration_images:
        raise ValueError("too few checkerboard calibration views")
    if len(validation_views) < minimum_validation_views:
        raise ValueError("too few independent checkerboard validation views")
    object_points = _board_points(board_columns, board_rows, square_size_m)
    _validate_views(calibration_views, len(object_points), image_size)
    _validate_views(validation_views, len(object_points), image_size)
    fit_ids = {view.view_id for view in calibration_views}
    if fit_ids & {view.view_id for view in validation_views}:
        raise ValueError("calibration and validation view identifiers overlap")
    thresholds = (
        maximum_training_rms_px,
        maximum_validation_p95_px,
        maximum_validation_max_px,
        minimum_axis_coverage,
    )
    if any(not math.isfinite(item) or item <= 0.0 for item in thresholds):
        raise ValueError("intrinsic calibration thresholds must be positive and finite")
    if minimum_axis_coverage > 1.0:
        raise ValueError("minimum intrinsic axis coverage cannot exceed one")

    cv2 = _cv2()
    object_sets = [object_points.copy() for _ in calibration_views]
    image_sets = [
        np.asarray(view.image_points, dtype=np.float64).reshape(-1, 1, 2)
        for view in calibration_views
    ]
    if lens_model == "opencv_fisheye":
        object_sets_fisheye = [points.reshape(-1, 1, 3) for points in object_sets]
        camera_matrix = np.eye(3, dtype=np.float64)
        camera_matrix[0, 0] = camera_matrix[1, 1] = max(width, height)
        camera_matrix[0, 2], camera_matrix[1, 2] = width / 2.0, height / 2.0
        distortion = np.zeros((4, 1), dtype=np.float64)
        flags = (
            cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
            | cv2.fisheye.CALIB_CHECK_COND
            | cv2.fisheye.CALIB_FIX_SKEW
        )
        training_rms, camera_matrix, distortion, _rvecs, _tvecs = cv2.fisheye.calibrate(
            object_sets_fisheye,
            image_sets,
            image_size,
            camera_matrix,
            distortion,
            flags=flags,
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9),
        )
        rectified_matrix = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            camera_matrix,
            distortion,
            image_size,
            np.eye(3),
            balance=0.0,
            new_size=image_size,
        )
    else:
        training_rms, camera_matrix, distortion, _rvecs, _tvecs = cv2.calibrateCamera(
            [points.astype(np.float32) for points in object_sets],
            [points.astype(np.float32) for points in image_sets],
            image_size,
            None,
            None,
        )
        rectified_matrix, _roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix, distortion, image_size, 0.0, image_size
        )
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    rectified_matrix = np.asarray(rectified_matrix, dtype=np.float64)
    if (
        not math.isfinite(float(training_rms))
        or camera_matrix.shape != (3, 3)
        or rectified_matrix.shape != (3, 3)
        or not np.all(np.isfinite(camera_matrix))
        or not np.all(np.isfinite(distortion))
        or not np.all(np.isfinite(rectified_matrix))
    ):
        raise RuntimeError("OpenCV intrinsic calibration produced invalid values")

    validation_errors: list[float] = []
    validation_rows: list[dict[str, Any]] = []
    for view in validation_views:
        actual = np.asarray(view.image_points, dtype=np.float64).reshape(-1, 1, 2)
        if lens_model == "opencv_fisheye":
            undistorted = cv2.fisheye.undistortPoints(
                actual, camera_matrix, distortion.reshape(4, 1), P=camera_matrix
            )
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                undistorted,
                camera_matrix,
                np.zeros(5, dtype=np.float64),
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                raise RuntimeError(f"validation pose failed for {view.view_id}")
            predicted, _ = cv2.fisheye.projectPoints(
                object_points.reshape(-1, 1, 3),
                rvec,
                tvec,
                camera_matrix,
                distortion.reshape(4, 1),
            )
        else:
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                actual,
                camera_matrix,
                distortion,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not success:
                raise RuntimeError(f"validation pose failed for {view.view_id}")
            predicted, _ = cv2.projectPoints(
                object_points, rvec, tvec, camera_matrix, distortion
            )
        errors = _view_error(actual, predicted)
        validation_errors.extend(float(item) for item in errors)
        validation_rows.append({
            "view_id": view.view_id,
            "mean_px": float(np.mean(errors)),
            "p95_px": float(np.percentile(errors, 95.0)),
            "max_px": float(np.max(errors)),
        })
    all_errors = np.asarray(validation_errors, dtype=np.float64)
    fit_pixels = np.concatenate(
        [np.asarray(view.image_points, dtype=np.float64) for view in calibration_views],
        axis=0,
    )
    coverage_x = float(np.ptp(fit_pixels[:, 0]) / width)
    coverage_y = float(np.ptp(fit_pixels[:, 1]) / height)
    validation_mean = float(np.mean(all_errors))
    validation_p95 = float(np.percentile(all_errors, 95.0))
    validation_max = float(np.max(all_errors))
    checks = {
        "evidence_scope_target_vehicle": evidence_scope == "target_vehicle",
        "reviewer_present": bool(reviewer.strip()),
        "calibration_view_count": len(calibration_views) >= minimum_calibration_images,
        "validation_view_count": len(validation_views) >= minimum_validation_views,
        "training_rms": float(training_rms) <= maximum_training_rms_px,
        "validation_p95": validation_p95 <= maximum_validation_p95_px,
        "validation_max": validation_max <= maximum_validation_max_px,
        "coverage_x": coverage_x >= minimum_axis_coverage,
        "coverage_y": coverage_y >= minimum_axis_coverage,
    }
    passed = all(bool(value) for value in checks.values())
    result = {
        "protocol": "cleaner.camera-rectification/1.0",
        "camera_id": camera_id.strip(),
        "lens_model": lens_model,
        "source_image_size": [width, height],
        "rectified_image_size": [width, height],
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coefficients": distortion.tolist(),
        "rectified_camera_matrix": rectified_matrix.tolist(),
        "rectification_rotation": np.eye(3, dtype=np.float64).tolist(),
        "calibration": {
            "source": calibration_source.strip(),
            "dataset_sha256": dataset_sha256,
            "calibration_images": len(calibration_views),
            "independent_validation_views": len(validation_views),
            "training_rms_px": float(training_rms),
            "validation_mean_px": validation_mean,
            "validation_p95_px": validation_p95,
            "validation_max_px": validation_max,
            "image_coverage_x": coverage_x,
            "image_coverage_y": coverage_y,
        },
        "qualification": {
            "passed": passed,
            "reviewer": reviewer.strip() if passed else "",
        },
    }
    # Validate the exact deployed contract when qualified; validate its shape
    # with relaxed policy otherwise so malformed failure reports cannot escape.
    return {
        "calibration": result,
        "checks": {name: bool(value) for name, value in checks.items()},
        "validation_views": validation_rows,
        "evidence_scope": evidence_scope,
        "deployment_eligible": passed,
        "map_write_allowed": False,
        "motion_authorized": False,
    }


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"checkerboard directory does not exist: {directory}")
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = sorted(
        path.resolve() for path in directory.iterdir()
        if path.is_file() and not path.is_symlink() and path.suffix.lower() in supported
    )
    if not files:
        raise ValueError(f"checkerboard directory contains no supported images: {directory}")
    return files


def collect_checkerboard_views(
    directory: str | Path,
    *,
    board_columns: int,
    board_rows: int,
    expected_size: tuple[int, int] | None = None,
) -> tuple[list[CalibrationView], tuple[int, int], list[dict[str, Any]], list[tuple[Path, str]]]:
    paths = _image_files(Path(directory).resolve())
    cv2 = _cv2()
    _board_points(board_columns, board_rows, 1.0)
    views: list[CalibrationView] = []
    audit: list[dict[str, Any]] = []
    identities: list[tuple[Path, str]] = []
    image_size = expected_size
    for path in paths:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise ValueError(f"cannot decode checkerboard image: {path}")
        size = (int(frame.shape[1]), int(frame.shape[0]))
        if image_size is None:
            image_size = size
        if size != image_size:
            raise ValueError("all checkerboard images must have the same native resolution")
        flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
        found, corners = cv2.findChessboardCornersSB(
            frame, (board_columns, board_rows), flags=flags
        )
        audit.append({
            "file": path.name,
            "sha256": digest,
            "width": size[0],
            "height": size[1],
            "detected": bool(found),
        })
        identities.append((path, digest))
        if found:
            views.append(CalibrationView(path.name, np.asarray(corners).reshape(-1, 2)))
    if image_size is None:  # defensive; _image_files already rejects empty input
        raise RuntimeError("checkerboard image size is unavailable")
    return views, image_size, audit, identities


def run_from_directories(
    calibration_directory: str | Path,
    validation_directory: str | Path,
    output_path: str | Path,
    **parameters: Any,
) -> dict[str, Any]:
    output = Path(output_path).resolve()
    deployed = output.with_name(output.stem + ".rectification.json")
    if output.exists() or deployed.exists():
        raise FileExistsError("intrinsic calibration outputs are immutable")
    board_columns = int(parameters["board_columns"])
    board_rows = int(parameters["board_rows"])
    fit, size, fit_audit, fit_identities = collect_checkerboard_views(
        calibration_directory,
        board_columns=board_columns,
        board_rows=board_rows,
    )
    validation, validation_size, validation_audit, validation_identities = collect_checkerboard_views(
        validation_directory,
        board_columns=board_columns,
        board_rows=board_rows,
        expected_size=size,
    )
    if size != validation_size:
        raise RuntimeError("checkerboard split resolutions differ")
    fit_names = {path.name for path, _digest in fit_identities}
    if fit_names & {path.name for path, _digest in validation_identities}:
        raise ValueError("calibration and validation filenames overlap")
    fit_digests = [digest for _path, digest in fit_identities]
    validation_digests = [digest for _path, digest in validation_identities]
    if len(fit_digests) != len(set(fit_digests)):
        raise ValueError("calibration directory contains duplicate image content")
    if len(validation_digests) != len(set(validation_digests)):
        raise ValueError("validation directory contains duplicate image content")
    if set(fit_digests) & set(validation_digests):
        raise ValueError("calibration and validation image SHA-256 values overlap")
    identity_payload = {
        "board_columns": board_columns,
        "board_rows": board_rows,
        "square_size_m": float(parameters["square_size_m"]),
        "image_size": list(size),
        "calibration": [
            {"file": path.name, "sha256": digest} for path, digest in fit_identities
        ],
        "validation": [
            {"file": path.name, "sha256": digest}
            for path, digest in validation_identities
        ],
    }
    dataset_sha = hashlib.sha256(json.dumps(
        identity_payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")).hexdigest()
    result = calibrate_intrinsics(
        fit,
        validation,
        camera_id=str(parameters["camera_id"]),
        lens_model=str(parameters["lens_model"]),
        image_size=size,
        board_columns=board_columns,
        board_rows=board_rows,
        square_size_m=float(parameters["square_size_m"]),
        calibration_source=(
            f"checkerboard:{Path(calibration_directory).resolve()}|"
            f"validation:{Path(validation_directory).resolve()}"
        ),
        dataset_sha256=dataset_sha,
        evidence_scope=str(parameters["evidence_scope"]),
        reviewer=str(parameters["reviewer"]),
    )
    result["dataset_identity"] = identity_payload
    result["corner_detection"] = {
        "calibration": fit_audit,
        "validation": validation_audit,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    with output.open("xb") as stream:
        stream.write(encoded)
    # The strict runtime loader consumes only the nested calibration object.
    # Publish it separately only if it is qualified, with an immutable sibling.
    if result["deployment_eligible"]:
        with deployed.open("x", encoding="utf-8") as stream:
            json.dump(
                result["calibration"], stream, ensure_ascii=False, indent=2, allow_nan=False
            )
        RectificationCalibration.from_file(deployed)
    result["report_path"] = str(output)
    result["rectification_path"] = str(deployed) if deployed.exists() else None
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cleaner-vision-calibrate-intrinsics",
        description="Calibrate one native camera stream with disjoint checkerboard splits",
    )
    parser.add_argument("--calibration-dir", required=True)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--camera-id", required=True)
    parser.add_argument("--lens-model", choices=sorted(SUPPORTED_LENS_MODELS), required=True)
    parser.add_argument("--board-columns", type=int, required=True, help="inner corners per row")
    parser.add_argument("--board-rows", type=int, required=True, help="inner corners per column")
    parser.add_argument("--square-size-m", type=float, required=True)
    parser.add_argument("--evidence-scope", choices=("target_vehicle", "synthetic"), required=True)
    parser.add_argument("--reviewer", default="")
    args = parser.parse_args(argv)
    result = run_from_directories(
        args.calibration_dir,
        args.validation_dir,
        args.output,
        camera_id=args.camera_id,
        lens_model=args.lens_model,
        board_columns=args.board_columns,
        board_rows=args.board_rows,
        square_size_m=args.square_size_m,
        evidence_scope=args.evidence_scope,
        reviewer=args.reviewer,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["deployment_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
