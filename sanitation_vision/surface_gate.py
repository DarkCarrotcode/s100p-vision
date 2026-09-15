from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image, ImageDraw

from .geometry import CameraModel
from .types import Detection


@dataclass(frozen=True)
class SurfaceGateResult:
    """Image-space evidence that a litter detection lies on traversable surface."""

    method: str
    sample_count: int
    traversable_count: int
    fraction: float
    minimum_fraction: float
    passed: bool

    def to_dict(self) -> dict:
        return asdict(self)


def validate_traversable_mask(
    mask: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """Return a boolean traversable mask after strict shape/value validation."""
    values = np.asarray(mask)
    if values.shape != (height, width):
        raise ValueError(
            f"traversable mask shape {values.shape} does not match camera {(height, width)}"
        )
    if values.dtype == np.bool_:
        return values.copy()
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("traversable mask must be boolean or integer binary data")
    unique = np.unique(values)
    if not np.all(np.isin(unique, (0, 1, 255))):
        raise ValueError("traversable mask must contain only 0/1 or 0/255")
    return values.astype(bool)


def _rasterize_polygon(
    polygon: tuple[tuple[float, float], ...] | list[tuple[float, float]],
    *,
    width: int,
    height: int,
) -> np.ndarray:
    image = Image.new("1", (width, height), 0)
    if len(polygon) >= 3:
        clipped = [
            (
                min(float(width - 1), max(0.0, float(x))),
                min(float(height - 1), max(0.0, float(y))),
            )
            for x, y in polygon
        ]
        ImageDraw.Draw(image).polygon(clipped, fill=1)
    return np.asarray(image, dtype=bool).copy()


def evaluate_litter_surface_support(
    detection: Detection,
    traversable_mask: np.ndarray,
    camera: CameraModel,
    *,
    ground_surface_classes: set[str] | frozenset[str] = frozenset({"leaf"}),
    minimum_fraction: float = 0.80,
) -> SurfaceGateResult:
    """Measure traversable support without projecting untrusted pixels to the map.

    Segmented ground-surface instances use visible polygon area. Box-only objects
    use their lower contact band, which avoids treating skyward box area as road.
    Camera self-occlusion polygons never count as valid support.
    """
    if not 0.0 <= minimum_fraction <= 1.0:
        raise ValueError("minimum traversable fraction must be in [0, 1]")
    surface = validate_traversable_mask(
        traversable_mask, width=camera.width, height=camera.height
    )
    if detection.label in ground_surface_classes and len(detection.polygon) >= 3:
        samples = _rasterize_polygon(
            detection.polygon, width=camera.width, height=camera.height
        )
        for polygon in getattr(camera, "excluded_image_polygons", ()):
            samples &= ~_rasterize_polygon(
                polygon, width=camera.width, height=camera.height
            )
        sample_count = int(np.count_nonzero(samples))
        traversable_count = int(np.count_nonzero(samples & surface))
        method = "visible_instance_polygon_area"
    else:
        raw_points = detection.contact_band_pixels()
        filter_excluded = getattr(camera, "filter_excluded_pixels", None)
        points = filter_excluded(raw_points) if filter_excluded is not None else raw_points
        sample_count = len(points)
        traversable_count = 0
        for u, v in points:
            column = min(camera.width - 1, max(0, int(round(u))))
            row = min(camera.height - 1, max(0, int(round(v))))
            traversable_count += int(surface[row, column])
        method = "visible_contact_band_points"
    fraction = traversable_count / sample_count if sample_count else 0.0
    return SurfaceGateResult(
        method=method,
        sample_count=sample_count,
        traversable_count=traversable_count,
        fraction=float(fraction),
        minimum_fraction=float(minimum_fraction),
        passed=bool(sample_count > 0 and fraction >= minimum_fraction),
    )
