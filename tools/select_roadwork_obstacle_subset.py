from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import zipfile

from tools.prepare_roadwork_obstacle_yolo import (
    CLASS_NAMES,
    KNOWN_INVALID_ANNOTATIONS,
    SPLIT_POLICIES,
    _annotation_invalid_reason,
    _group_id,
    _read_member,
    _role_id,
)


def _size_bin(annotation: dict, image: dict) -> str:
    width = float(image.get("width", 0))
    height = float(image.get("height", 0))
    bbox = [float(value) for value in annotation["bbox"]]
    ratio = bbox[2] * bbox[3] / (width * height)
    if ratio < 0.0005:
        return "small"
    if ratio < 0.005:
        return "medium"
    return "large"


def _stable_tie(seed: int, split: str, filename: str) -> int:
    digest = hashlib.sha256(f"{seed}:{split}:{filename}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _candidates(dataset: dict, split: str, seed: int) -> list[dict]:
    categories = {int(item["id"]): str(item["name"]) for item in dataset["categories"]}
    annotations_by_image: dict[int, list[dict]] = {
        int(item["id"]): [] for item in dataset["images"]
    }
    for annotation in dataset["annotations"]:
        annotations_by_image[int(annotation["image_id"])].append(annotation)
    candidates = []
    for image in dataset["images"]:
        image_id = int(image["id"])
        features: set[str] = set()
        class_counts: Counter[str] = Counter()
        role_counts: Counter[str] = Counter()
        usable_annotations = 0
        for annotation in annotations_by_image[image_id]:
            name = categories[int(annotation["category_id"])]
            role_id = _role_id(name)
            if role_id is None:
                continue
            reason = _annotation_invalid_reason(annotation)
            if reason is not None:
                if int(annotation["id"]) not in KNOWN_INVALID_ANNOTATIONS:
                    raise ValueError(
                        f"unexpected invalid annotation {annotation['id']}: {reason}"
                    )
                continue
            role = CLASS_NAMES[role_id]
            size = _size_bin(annotation, image)
            features.update((f"class:{name}", f"role:{role}", f"size:{role}:{size}"))
            class_counts[name] += 1
            role_counts[role] += 1
            usable_annotations += 1
        if usable_annotations == 0:
            features.add("mapped-negative")
        filename = str(image["file_name"])
        candidates.append({
            "filename": filename,
            "member": f"images/{filename}",
            "image_id": image_id,
            "group": _group_id(image),
            "city": str(image.get("city_name", "")),
            "features": features,
            "class_counts": class_counts,
            "role_counts": role_counts,
            "usable_annotations": usable_annotations,
            "stable_tie": _stable_tie(seed, split, filename),
        })
    return candidates


def select_candidates(
    candidates: list[dict],
    count: int,
    *,
    max_images_per_group: int = 1,
) -> tuple[list[dict], set[str]]:
    if count <= 0:
        raise ValueError("selection count must be positive")
    if max_images_per_group <= 0:
        raise ValueError("max_images_per_group must be positive")
    groups = {item["group"] for item in candidates}
    capacity = sum(
        min(max_images_per_group, sum(item["group"] == group for item in candidates))
        for group in groups
    )
    if capacity < count:
        raise ValueError(
            f"requested {count} samples but atomic source groups provide capacity {capacity} "
            f"at max_images_per_group={max_images_per_group}"
        )
    feature_frequency = Counter(
        feature for item in candidates for feature in item["features"]
    )
    uncovered = set(feature_frequency)
    selected: list[dict] = []
    selected_filenames: set[str] = set()
    group_counts: Counter[str] = Counter()
    while len(selected) < count:
        available = [
            item
            for item in candidates
            if item["filename"] not in selected_filenames
            and group_counts[item["group"]] < max_images_per_group
        ]
        if not available:
            raise ValueError("no source-group capacity remains")
        unused_group_items = [item for item in available if group_counts[item["group"]] == 0]
        if unused_group_items:
            available = unused_group_items

        def rank(item: dict) -> tuple[float, float, int, int]:
            new_weight = sum(
                1.0 / feature_frequency[feature]
                for feature in item["features"] & uncovered
            )
            diversity_weight = sum(
                1.0 / feature_frequency[feature] for feature in item["features"]
            )
            return (
                new_weight,
                diversity_weight,
                min(item["usable_annotations"], 50),
                -item["stable_tie"],
            )

        chosen = max(available, key=rank)
        selected.append(chosen)
        selected_filenames.add(chosen["filename"])
        group_counts[chosen["group"]] += 1
        uncovered.difference_update(chosen["features"])
    return selected, uncovered


def select_frozen_validation(
    candidates: list[dict],
    frozen_report: dict,
    count: int,
    *,
    split_policy: str,
    annotation_archive_sha256: str,
    max_images_per_group: int,
) -> tuple[list[dict], set[str]]:
    if frozen_report.get("schema") not in {
        "roadwork-obstacle-subset-selection/1",
        "roadwork-obstacle-subset-selection/2",
    }:
        raise ValueError("frozen validation selection schema is not supported")
    if frozen_report.get("split_policy") != split_policy:
        raise ValueError("frozen validation split policy differs from the requested policy")
    if frozen_report.get("annotation_archive_sha256") != annotation_archive_sha256:
        raise ValueError("frozen validation annotation archive hash differs from the current archive")
    records = frozen_report.get("splits", {}).get("val", {}).get("records")
    if not isinstance(records, list) or len(records) != count:
        raise ValueError(
            f"frozen validation must contain exactly {count} records, got "
            f"{None if not isinstance(records, list) else len(records)}"
        )
    filenames = [str(record.get("filename", "")) for record in records]
    if not all(filenames) or len(filenames) != len(set(filenames)):
        raise ValueError("frozen validation filenames must be present and unique")
    by_filename = {item["filename"]: item for item in candidates}
    missing = [filename for filename in filenames if filename not in by_filename]
    if missing:
        raise ValueError(f"frozen validation images are absent from source annotations: {missing[:3]}")
    selected = [by_filename[filename] for filename in filenames]
    for frozen, current in zip(records, selected):
        if frozen.get("group") != current["group"]:
            raise ValueError(f"frozen validation source group drift: {current['filename']}")
        if frozen.get("image_id") != current["image_id"]:
            raise ValueError(f"frozen validation image id drift: {current['filename']}")
    group_counts = Counter(item["group"] for item in selected)
    if group_counts and max(group_counts.values()) > max_images_per_group:
        raise ValueError("frozen validation exceeds the requested per-group image limit")
    all_features = {feature for item in candidates for feature in item["features"]}
    covered = {feature for item in selected for feature in item["features"]}
    return selected, all_features - covered


def select_subset(
    annotations: Path,
    output: Path,
    *,
    split_policy: str = "pittsburgh_domain",
    images_per_split: int = 16,
    train_images: int | None = None,
    validation_images: int | None = None,
    train_max_images_per_group: int = 1,
    validation_max_images_per_group: int = 1,
    seed: int = 20260907,
    frozen_validation_selection: Path | None = None,
) -> dict:
    if split_policy not in SPLIT_POLICIES:
        raise ValueError(f"unknown split policy: {split_policy}")
    if images_per_split <= 0:
        raise ValueError("images_per_split must be positive")
    requested_images = {
        "train": images_per_split if train_images is None else train_images,
        "val": images_per_split if validation_images is None else validation_images,
    }
    max_images_by_split = {
        "train": train_max_images_per_group,
        "val": validation_max_images_per_group,
    }
    if any(value <= 0 for value in requested_images.values()):
        raise ValueError("split image counts must be positive")
    if any(value <= 0 for value in max_images_by_split.values()):
        raise ValueError("per-group image limits must be positive")
    annotations = annotations.resolve()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {output}")
    annotation_archive_sha256 = hashlib.sha256(annotations.read_bytes()).hexdigest()
    frozen_validation_path = None
    frozen_validation_sha256 = None
    frozen_validation_report = None
    if frozen_validation_selection is not None:
        frozen_validation_path = frozen_validation_selection.resolve()
        if not frozen_validation_path.is_file():
            raise ValueError(f"frozen validation selection is missing: {frozen_validation_path}")
        frozen_validation_sha256 = hashlib.sha256(frozen_validation_path.read_bytes()).hexdigest()
        frozen_validation_report = json.loads(frozen_validation_path.read_text(encoding="utf-8"))
    report_splits = {}
    selected_files: dict[str, tuple[list[str], list[str]]] = {}
    combined_filenames = []
    combined_members = []
    with zipfile.ZipFile(annotations) as archive:
        for split, member in SPLIT_POLICIES[split_policy].items():
            dataset = _read_member(archive, member)
            candidates = _candidates(dataset, split, seed)
            if split == "val" and frozen_validation_report is not None:
                selected, uncovered = select_frozen_validation(
                    candidates,
                    frozen_validation_report,
                    requested_images[split],
                    split_policy=split_policy,
                    annotation_archive_sha256=annotation_archive_sha256,
                    max_images_per_group=max_images_by_split[split],
                )
            else:
                selected, uncovered = select_candidates(
                    candidates,
                    requested_images[split],
                    max_images_per_group=max_images_by_split[split],
                )
            filenames = [item["filename"] for item in selected]
            members = [item["member"] for item in selected]
            selected_files[split] = (filenames, members)
            combined_filenames.extend(filenames)
            combined_members.extend(members)
            class_counts: Counter[str] = Counter()
            role_counts: Counter[str] = Counter()
            for item in selected:
                class_counts.update(item["class_counts"])
                role_counts.update(item["role_counts"])
            report_splits[split] = {
                "source_member": member,
                "source_candidates": len(candidates),
                "selected_images": len(selected),
                "selected_groups": len({item["group"] for item in selected}),
                "max_images_per_group": max_images_by_split[split],
                "actual_max_images_per_group": max(
                    Counter(item["group"] for item in selected).values()
                ),
                "selected_cities": dict(sorted(Counter(item["city"] for item in selected).items())),
                "class_instances": dict(sorted(class_counts.items())),
                "role_instances": dict(sorted(role_counts.items())),
                "uncovered_features": sorted(uncovered),
                "records": [{
                    "filename": item["filename"],
                    "member": item["member"],
                    "image_id": item["image_id"],
                    "group": item["group"],
                    "city": item["city"],
                    "features": sorted(item["features"]),
                    "class_counts": dict(sorted(item["class_counts"].items())),
                    "role_counts": dict(sorted(item["role_counts"].items())),
                } for item in selected],
            }
    if len(combined_filenames) != len(set(combined_filenames)):
        raise ValueError("selected filenames overlap across source splits")
    report = {
        "schema": "roadwork-obstacle-subset-selection/2",
        "annotation_archive": str(annotations),
        "annotation_archive_sha256": annotation_archive_sha256,
        "split_policy": split_policy,
        "images_per_split": images_per_split,
        "requested_images": requested_images,
        "max_images_per_group": max_images_by_split,
        "seed": seed,
        "selection_method": (
            "Greedy weighted set cover prioritizes rare source classes and static/dynamic "
            "small-medium-large bbox strata. It selects one image from each available atomic "
            "source group before adding bounded extra train frames, then fills by rare-feature "
            "diversity with a seeded SHA-256 tie break. When frozen_validation_selection is set, "
            "the validation filenames, image IDs, source groups, order, split policy, and annotation "
            "archive hash are inherited exactly from that report."
        ),
        "frozen_validation_selection": (
            str(frozen_validation_path) if frozen_validation_path is not None else None
        ),
        "frozen_validation_selection_sha256": frozen_validation_sha256,
        "splits": report_splits,
        "total_selected_images": len(combined_filenames),
        "candidate_training_only": True,
        "target_vehicle_deployment_eligible": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    for split, (filenames, members) in selected_files.items():
        (output / f"{split}_filenames.txt").write_text(
            "\n".join(filenames) + "\n", encoding="utf-8"
        )
        (output / f"{split}_members.txt").write_text(
            "\n".join(members) + "\n", encoding="utf-8"
        )
    (output / "all_filenames.txt").write_text(
        "\n".join(combined_filenames) + "\n", encoding="utf-8"
    )
    (output / "all_members.txt").write_text(
        "\n".join(combined_members) + "\n", encoding="utf-8"
    )
    (output / "selection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a group-diverse ROADWork obstacle audit/training subset")
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-policy", choices=sorted(SPLIT_POLICIES), default="pittsburgh_domain")
    parser.add_argument("--images-per-split", type=int, default=16)
    parser.add_argument("--train-images", type=int)
    parser.add_argument("--validation-images", type=int)
    parser.add_argument("--train-max-images-per-group", type=int, default=1)
    parser.add_argument("--validation-max-images-per-group", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260907)
    parser.add_argument("--frozen-validation-selection", type=Path)
    args = parser.parse_args()
    report = select_subset(
        args.annotations,
        args.output,
        split_policy=args.split_policy,
        images_per_split=args.images_per_split,
        train_images=args.train_images,
        validation_images=args.validation_images,
        train_max_images_per_group=args.train_max_images_per_group,
        validation_max_images_per_group=args.validation_max_images_per_group,
        seed=args.seed,
        frozen_validation_selection=args.frozen_validation_selection,
    )
    print(json.dumps({
        "total_selected_images": report["total_selected_images"],
        "splits": {
            split: {key: value for key, value in payload.items() if key != "records"}
            for split, payload in report["splits"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
