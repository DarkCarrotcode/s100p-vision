from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Callable

from tools.create_review_signoff import build_signoff_template
from tools.finalize_vehicle_dataset import DatasetValidationError, validate_release_inputs


def rejected_reason(action: Callable[[], Any]) -> str | None:
    try:
        action()
    except DatasetValidationError as error:
        return str(error)
    return None


def approve(signoff: dict[str, Any], *, empty_confirmed: bool = False) -> None:
    for row in signoff["images"].values():
        row.update(
            {
                "status": "approved",
                "reviewer": "demo-human-reviewer",
                "reviewed_utc": "2026-09-04T10:00:00+08:00",
            }
        )
        if row["annotation_count"] == 0:
            row["empty_confirmed"] = empty_confirmed


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic reviewed-annotation integrity fault evidence")
    parser.add_argument("--capture-manifest", default="data/finalize_demo/dataset_manifest.json")
    parser.add_argument("--reviewed-coco", default="data/finalize_demo/reviewed_coco.json")
    parser.add_argument("--review-signoff", default="data/finalize_demo/review_signoff.json")
    parser.add_argument("--group-splits", default="data/finalize_demo/group_splits.json")
    parser.add_argument("--output", default="output/annotation_integrity_demo_v4/report.json")
    args = parser.parse_args()
    capture_path = Path(args.capture_manifest).resolve()
    root = capture_path.parent
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    coco = json.loads(Path(args.reviewed_coco).resolve().read_text(encoding="utf-8"))
    signoff = json.loads(Path(args.review_signoff).resolve().read_text(encoding="utf-8"))
    splits = json.loads(Path(args.group_splits).resolve().read_text(encoding="utf-8"))

    safe = validate_release_inputs(capture, coco, signoff, splits, root)

    edited = deepcopy(coco)
    edited["annotations"][0]["category_id"] = 1
    edited_reason = rejected_reason(lambda: validate_release_inputs(capture, edited, signoff, splits, root))

    outside = deepcopy(coco)
    outside["annotations"][0]["segmentation"][0][0] = -1
    outside_reason = rejected_reason(lambda: validate_release_inputs(capture, outside, signoff, splits, root))

    self_intersection = deepcopy(coco)
    self_intersection["annotations"][0]["segmentation"] = [[430, 510, 560, 590, 430, 590, 560, 510]]
    self_intersection_reason = rejected_reason(
        lambda: validate_release_inputs(capture, self_intersection, signoff, splits, root)
    )

    empty = deepcopy(coco)
    empty["annotations"] = []
    empty_signoff = build_signoff_template(capture, empty)
    approve(empty_signoff, empty_confirmed=False)
    empty_reason = rejected_reason(lambda: validate_release_inputs(capture, empty, empty_signoff, splits, root))

    report = {
        "schema": "sanitation-annotation-integrity-demo/4",
        "evidence_scope": "fixture",
        "safe_release": {
            "frames": len(safe["frames"]),
            "annotations": sum(len(rows) for rows in safe["annotations_by_source"].values()),
            "split_counts": dict(safe["split_counts"]),
            "derived_first_annotation_bbox": safe["normalized_coco"]["annotations"][0]["bbox"],
            "derived_first_annotation_area_px2": safe["normalized_coco"]["annotations"][0]["area"],
            "accepted": True,
        },
        "fault_injection": {
            "annotation_edited_after_signoff": {"rejected": edited_reason is not None, "reason": edited_reason},
            "polygon_outside_image": {"rejected": outside_reason is not None, "reason": outside_reason},
            "self_intersecting_polygon": {
                "rejected": self_intersection_reason is not None,
                "reason": self_intersection_reason,
            },
            "unconfirmed_empty_frame": {"rejected": empty_reason is not None, "reason": empty_reason},
        },
        "checks": {
            "safe_release_accepted": True,
            "bbox_and_area_derived_from_polygon": (
                safe["normalized_coco"]["annotations"][0]["bbox"] == [430.0, 500.0, 180.0, 90.0]
                and safe["normalized_coco"]["annotations"][0]["area"] == 11837.5
            ),
            "post_review_edit_rejected": edited_reason is not None and "exact reviewed COCO" in edited_reason,
            "out_of_bounds_polygon_rejected": outside_reason is not None and "outside" in outside_reason,
            "self_intersection_rejected": self_intersection_reason is not None
            and "self-intersects" in self_intersection_reason,
            "empty_requires_explicit_confirmation": empty_reason is not None
            and "empty_confirmed=true" in empty_reason,
        },
        "scope": (
            "Deterministic release-gate regression using the bundled reviewed fixture. It proves fail-closed "
            "dataset publication semantics, not target-camera annotation accuracy."
        ),
    }
    report["passed"] = all(report["checks"].values())
    output = Path(args.output).resolve()
    if output.exists():
        raise SystemExit(f"Refusing to overwrite annotation integrity report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
