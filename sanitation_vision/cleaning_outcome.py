from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any

from PIL import Image, ImageDraw

from .deployment_evidence import canonical_sha256, is_sha256, sha256_file


CLEANING_OUTCOME_SCHEMA = "sanitation-cleaning-outcome/1"
CLEANING_OUTCOME_LIMITS = {
    "minimum_discrete_litter_instances": 10,
    "minimum_leaf_pixels": 10000,
    "minimum_recovery": 0.95,
}
ALLOWED_CLEANING_MATERIALS = frozenset({
    "leaf", "paper", "plastic", "cigarette_butt", "metal", "glass",
    "organic", "textile", "mixed_other",
})
ALLOWED_CLEANING_SURFACE_CONDITIONS = frozenset({
    "dry_asphalt", "wet_asphalt", "dry_concrete", "wet_concrete",
    "dry_paving", "wet_paving", "dry_tile", "wet_tile",
    "dry_gravel", "wet_gravel",
})
_MATERIAL_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(
    a: tuple[float, float], b: tuple[float, float], point: tuple[float, float]
) -> bool:
    return (
        min(a[0], b[0]) - 1e-9 <= point[0] <= max(a[0], b[0]) + 1e-9
        and min(a[1], b[1]) - 1e-9 <= point[1] <= max(a[1], b[1]) + 1e-9
        and abs(_cross(a, b, point)) <= 1e-9
    )


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)
    if ((ab_c > 1e-9 and ab_d < -1e-9) or (ab_c < -1e-9 and ab_d > 1e-9)) and (
        (cd_a > 1e-9 and cd_b < -1e-9) or (cd_a < -1e-9 and cd_b > 1e-9)
    ):
        return True
    return (
        _on_segment(a, b, c)
        or _on_segment(a, b, d)
        or _on_segment(c, d, a)
        or _on_segment(c, d, b)
    )


def _simple_polygon(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) > 3 and points[0] == points[-1]:
        points = points[:-1]
    if len(points) < 3 or len(set(points)) != len(points):
        raise ValueError("cleaning audit polygon repeats vertices")
    edges = [(points[index], points[(index + 1) % len(points)]) for index in range(len(points))]
    for index, (a, b) in enumerate(edges):
        if a == b:
            raise ValueError("cleaning audit polygon has a zero-length edge")
        for other in range(index + 1, len(edges)):
            if other == index + 1 or (index == 0 and other == len(edges) - 1):
                continue
            if _segments_intersect(a, b, *edges[other]):
                raise ValueError("cleaning audit polygon self-intersects")
    return points


def _timestamp(value: Any, *, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO-8601 timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include a timezone")
    return parsed


def _load_coco(path: Path, image_path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("cleaning audit COCO must be an object")
    images = payload.get("images")
    categories = payload.get("categories")
    annotations = payload.get("annotations")
    if not isinstance(images, list) or len(images) != 1:
        raise ValueError("cleaning audit COCO must contain exactly one image")
    if not isinstance(categories, list) or not isinstance(annotations, list):
        raise ValueError("cleaning audit COCO lacks categories or annotations")
    category_by_id = {
        int(row["id"]): str(row["name"])
        for row in categories if isinstance(row, dict)
    }
    if not category_by_id or any(name not in {"litter", "leaf"} for name in category_by_id.values()):
        raise ValueError("cleaning audit categories may contain only litter and leaf")
    image_row = images[0]
    if not isinstance(image_row, dict):
        raise ValueError("cleaning audit image record is invalid")
    with Image.open(image_path) as image:
        width, height = image.size
    if int(image_row.get("width", -1)) != width or int(image_row.get("height", -1)) != height:
        raise ValueError("cleaning audit COCO dimensions differ from the image")
    image_id = int(image_row["id"])
    annotation_ids: set[int] = set()
    litter_count = 0
    litter_by_material: dict[str, int] = {}
    leaf_mask = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(leaf_mask)
    for row in annotations:
        if not isinstance(row, dict) or int(row.get("image_id", -1)) != image_id:
            raise ValueError("cleaning audit annotation references another image")
        identifier = int(row["id"])
        if identifier in annotation_ids:
            raise ValueError("cleaning audit annotation ids must be unique")
        annotation_ids.add(identifier)
        category = category_by_id.get(int(row.get("category_id", -1)))
        if category is None or row.get("iscrowd", 0) not in {0, False}:
            raise ValueError("cleaning audit annotation category/iscrowd is invalid")
        attributes = row.get("attributes")
        material = str(attributes.get("material", "")).strip().casefold() if isinstance(attributes, dict) else ""
        if not _MATERIAL_PATTERN.fullmatch(material):
            raise ValueError("cleaning audit annotation requires a normalized material")
        if material not in ALLOWED_CLEANING_MATERIALS:
            raise ValueError("cleaning audit annotation uses an unsupported material")
        if (category == "leaf") != (material == "leaf"):
            raise ValueError("leaf annotations must use material=leaf and litter must not")
        segmentation = row.get("segmentation")
        if not isinstance(segmentation, list) or not segmentation:
            raise ValueError("cleaning audit requires polygon segmentation for every instance")
        polygons = []
        for flat in segmentation:
            if not isinstance(flat, list) or len(flat) < 6 or len(flat) % 2:
                raise ValueError("cleaning audit polygon is invalid")
            values = [float(value) for value in flat]
            if any(not math.isfinite(value) for value in values):
                raise ValueError("cleaning audit polygon contains non-finite coordinates")
            points = _simple_polygon(list(zip(values[0::2], values[1::2])))
            if any(not (0.0 <= x < width and 0.0 <= y < height) for x, y in points):
                raise ValueError("cleaning audit polygon is outside the image")
            area = abs(sum(
                x1 * y2 - x2 * y1
                for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
            )) / 2.0
            if area <= 0.5:
                raise ValueError("cleaning audit polygon is degenerate")
            polygons.append(points)
        if category == "litter":
            litter_count += 1
            litter_by_material[material] = litter_by_material.get(material, 0) + 1
        else:
            for polygon in polygons:
                draw.polygon(polygon, fill=1)
    leaf_pixels = int(sum(leaf_mask.histogram()[1:]))
    return {
        "width": width,
        "height": height,
        "litter_instances": litter_count,
        "leaf_pixels": leaf_pixels,
        "litter_instances_by_material": dict(sorted(litter_by_material.items())),
        "leaf_pixels_by_material": {"leaf": leaf_pixels} if leaf_pixels else {},
    }


def analyze_cleaning_outcome(
    before_image: Path,
    before_coco: Path,
    after_image: Path,
    after_coco: Path,
    metadata: dict[str, Any],
    *,
    minimum_discrete_litter_instances: int = 10,
    minimum_leaf_pixels: int = 10000,
    minimum_recovery: float = 0.95,
) -> dict[str, Any]:
    if minimum_discrete_litter_instances < 1 or minimum_leaf_pixels < 1:
        raise ValueError("cleaning outcome support minimums must be positive")
    if not 0.0 < minimum_recovery <= 1.0:
        raise ValueError("minimum_recovery must be in (0, 1]")
    if not isinstance(metadata, dict) or metadata.get("schema") != "sanitation-cleaning-audit-metadata/1":
        raise ValueError("cleaning outcome metadata has an unsupported schema")
    for name in (
        "trial_id", "layout_id", "camera_pose_id", "surface_condition",
        "trial_operator_name", "reviewer_name",
    ):
        if not isinstance(metadata.get(name), str) or not metadata[name].strip():
            raise ValueError(f"cleaning outcome metadata requires {name}")
    surface_condition = metadata["surface_condition"].strip().casefold()
    if surface_condition not in ALLOWED_CLEANING_SURFACE_CONDITIONS:
        raise ValueError("cleaning outcome metadata uses an unsupported surface_condition")
    if metadata["trial_operator_name"].strip().casefold() == metadata["reviewer_name"].strip().casefold():
        raise ValueError("cleaning outcome reviewer must differ from the trial operator")
    before_time = _timestamp(metadata.get("before_captured_at"), name="before_captured_at")
    after_time = _timestamp(metadata.get("after_captured_at"), name="after_captured_at")
    reviewed_time = _timestamp(metadata.get("reviewed_at"), name="reviewed_at")
    if after_time <= before_time:
        raise ValueError("after image must be captured after before image")
    if reviewed_time < after_time:
        raise ValueError("cleaning outcome review must occur after the after image")
    if metadata.get("independent_reviewer") is not True:
        raise ValueError("cleaning outcome requires an independent reviewer")
    if metadata.get("fixed_scene_no_new_litter") is not True:
        raise ValueError("cleaning outcome requires a fixed scene with no new litter")
    if sha256_file(before_image) == sha256_file(after_image):
        raise ValueError("before and after cleaning images must differ")
    before = _load_coco(before_coco, before_image)
    after = _load_coco(after_coco, after_image)
    if (before["width"], before["height"]) != (after["width"], after["height"]):
        raise ValueError("before and after cleaning image dimensions differ")
    if after["litter_instances"] > before["litter_instances"]:
        raise ValueError("after audit has more discrete litter than before")
    if after["leaf_pixels"] > before["leaf_pixels"]:
        raise ValueError("after audit has more leaf pixels than before")
    material_sources = {
        f"litter:{name}": count
        for name, count in before["litter_instances_by_material"].items()
    }
    material_sources.update({
        f"leaf:{name}": count
        for name, count in before["leaf_pixels_by_material"].items()
    })
    material_residuals = {
        f"litter:{name}": count
        for name, count in after["litter_instances_by_material"].items()
    }
    material_residuals.update({
        f"leaf:{name}": count
        for name, count in after["leaf_pixels_by_material"].items()
    })
    if any(
        key not in material_sources or residual > material_sources[key]
        for key, residual in material_residuals.items()
    ):
        raise ValueError("after audit contains a new material or more material-specific residue")
    material_recovery = {
        key: (count - material_residuals.get(key, 0)) / count
        for key, count in sorted(material_sources.items())
    }
    recoveries: dict[str, float] = {}
    if before["litter_instances"] > 0:
        recoveries["discrete_litter"] = (
            before["litter_instances"] - after["litter_instances"]
        ) / before["litter_instances"]
    if before["leaf_pixels"] > 0:
        recoveries["leaf"] = (
            before["leaf_pixels"] - after["leaf_pixels"]
        ) / before["leaf_pixels"]
    coverage = min(recoveries.values()) if recoveries else 0.0
    checks = {
        "independent_reviewer": True,
        "fixed_scene_no_new_litter": True,
        "different_before_after_images": True,
        "same_image_dimensions": True,
        "at_least_one_supported_modality": bool(recoveries),
        "discrete_litter_support": (
            before["litter_instances"] == 0
            or before["litter_instances"] >= minimum_discrete_litter_instances
        ),
        "leaf_area_support": (
            before["leaf_pixels"] == 0
            or before["leaf_pixels"] >= minimum_leaf_pixels
        ),
        "minimum_recovery": bool(recoveries) and all(
            value >= minimum_recovery for value in recoveries.values()
        ),
        "per_material_minimum_recovery": bool(material_recovery) and all(
            value >= minimum_recovery for value in material_recovery.values()
        ),
    }
    materials = sorted({key.split(":", 1)[1] for key in material_recovery})
    return {
        "trial_id": metadata["trial_id"],
        "layout_id": metadata["layout_id"],
        "camera_pose_id": metadata["camera_pose_id"],
        "surface_condition": surface_condition,
        "materials": materials,
        "review": {
            "trial_operator_name": metadata["trial_operator_name"],
            "reviewer_name": metadata["reviewer_name"],
            "reviewed_at": metadata["reviewed_at"],
            "independent_reviewer": True,
        },
        "before": before,
        "after": after,
        "recovery": recoveries,
        "material_recovery": material_recovery,
        "litter_coverage": coverage,
        "gates": {
            "minimum_discrete_litter_instances": minimum_discrete_litter_instances,
            "minimum_leaf_pixels": minimum_leaf_pixels,
            "minimum_recovery": minimum_recovery,
        },
        "checks": checks,
        "qualified": all(checks.values()),
    }


def validate_cleaning_outcome(
    reference: Any,
    *,
    expected_trial_id: str,
    expected_layout_id: str | None = None,
    verify_files: bool = True,
) -> dict[str, Any]:
    if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
        raise ValueError("cleaning outcome reference is missing")
    path = Path(reference["path"]).resolve()
    if not is_sha256(reference.get("sha256")) or (
        verify_files and (not path.is_file() or sha256_file(path) != reference["sha256"])
    ):
        raise ValueError("cleaning outcome receipt is missing or changed")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not (
        isinstance(payload, dict)
        and payload.get("schema") == CLEANING_OUTCOME_SCHEMA
        and payload.get("evidence_scope") == "target_vehicle"
        and payload.get("trial_id") == expected_trial_id
        and (expected_layout_id is None or payload.get("layout_id") == expected_layout_id)
        and payload.get("qualified") is True
    ):
        raise ValueError("cleaning outcome receipt is invalid or unqualified")
    inputs = payload.get("inputs")
    gates = payload.get("gates")
    if not isinstance(inputs, dict) or not isinstance(gates, dict):
        raise ValueError("cleaning outcome provenance or gates are missing")
    for name, required in CLEANING_OUTCOME_LIMITS.items():
        value = gates.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"cleaning outcome gate is invalid: {name}")
        if name == "minimum_recovery":
            if float(value) < required:
                raise ValueError("cleaning outcome weakens recovery threshold")
        elif int(value) < required:
            raise ValueError(f"cleaning outcome weakens support threshold: {name}")
    normalized: dict[str, dict[str, str]] = {}
    for name in ("before_image", "before_coco", "after_image", "after_coco", "metadata"):
        row = inputs.get(name)
        if not isinstance(row, dict) or not isinstance(row.get("path"), str) or not is_sha256(row.get("sha256")):
            raise ValueError(f"cleaning outcome input is invalid: {name}")
        source = Path(row["path"]).resolve()
        if verify_files and (not source.is_file() or sha256_file(source) != row["sha256"]):
            raise ValueError(f"cleaning outcome source is missing or changed: {name}")
        normalized[name] = {"path": str(source), "sha256": row["sha256"]}
    reproduced = analyze_cleaning_outcome(
        Path(normalized["before_image"]["path"]),
        Path(normalized["before_coco"]["path"]),
        Path(normalized["after_image"]["path"]),
        Path(normalized["after_coco"]["path"]),
        json.loads(Path(normalized["metadata"]["path"]).read_text(encoding="utf-8")),
        minimum_discrete_litter_instances=int(gates["minimum_discrete_litter_instances"]),
        minimum_leaf_pixels=int(gates["minimum_leaf_pixels"]),
        minimum_recovery=float(gates["minimum_recovery"]),
    )
    for name in (
        "trial_id", "layout_id", "camera_pose_id", "surface_condition", "materials",
        "review", "before", "after", "recovery", "material_recovery",
        "litter_coverage", "gates", "checks", "qualified",
    ):
        if reproduced[name] != payload.get(name):
            raise ValueError(f"cleaning outcome {name} differs from source evidence")
    receipt_id = payload.get("receipt_id")
    if not is_sha256(receipt_id) or receipt_id != canonical_sha256({
        key: value for key, value in payload.items() if key != "receipt_id"
    }):
        raise ValueError("cleaning outcome content ID is invalid")
    return {
        "path": str(path),
        "sha256": reference["sha256"],
        "receipt_id": receipt_id,
        "trial_id": expected_trial_id,
        "layout_id": payload["layout_id"],
        "camera_pose_id": payload["camera_pose_id"],
        "surface_condition": payload["surface_condition"],
        "materials": payload["materials"],
        "litter_coverage": float(payload["litter_coverage"]),
        "before": payload["before"],
        "after": payload["after"],
        "recovery": payload["recovery"],
        "material_recovery": payload["material_recovery"],
        "inputs": normalized,
    }
