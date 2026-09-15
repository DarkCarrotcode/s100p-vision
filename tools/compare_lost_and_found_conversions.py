from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = "lost-and-found-yolo-conversion/1"
CONFIG_FIELDS = (
    "seed",
    "validation_fraction_within_official_train",
    "crop_xyxy",
    "output_size_wh",
    "simplify_pixels_at_source_resolution",
)
CONTENT_FIELDS = (
    "source_image_sha256",
    "source_mask_sha256",
    "image_sha256",
    "label_sha256",
    "location",
    "sequence",
    "instances",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.resolve().read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA:
        raise ValueError(f"{path} schema must be {SCHEMA}")
    return report


def record_key(record: dict[str, Any]) -> str:
    return f'{record["source_image_sha256"]}:{record["source_mask_sha256"]}'


def index_records(report: dict[str, Any], split: str) -> dict[str, dict[str, Any]]:
    records = report["splits"][split]["records"]
    indexed = {record_key(record): record for record in records}
    if len(indexed) != len(records):
        raise ValueError(f"duplicate source-content identity in {split}")
    return indexed


def compare_reports(baseline_path: Path, complete_path: Path) -> dict[str, Any]:
    baseline = load_report(baseline_path)
    complete = load_report(complete_path)
    if baseline.get("source_subset") != "train":
        raise ValueError("baseline report must be the sealed train-only conversion")
    if baseline.get("official_test_complete") is not False:
        raise ValueError("baseline report unexpectedly opened the official test")
    if complete.get("source_subset") != "all":
        raise ValueError("complete report must use source_subset=all")
    if complete.get("official_test_complete") is not True:
        raise ValueError("complete report does not contain the official test")

    configuration_equal = all(baseline.get(field) == complete.get(field) for field in CONFIG_FIELDS)
    if not configuration_equal:
        differences = {
            field: {"baseline": baseline.get(field), "complete": complete.get(field)}
            for field in CONFIG_FIELDS
            if baseline.get(field) != complete.get(field)
        }
        raise ValueError(f"conversion configuration drift: {differences}")

    split_results: dict[str, Any] = {}
    all_equal = True
    for split in ("train", "val"):
        old = index_records(baseline, split)
        new = index_records(complete, split)
        missing = sorted(set(old) - set(new))
        added = sorted(set(new) - set(old))
        mismatches: list[dict[str, Any]] = []
        for key in sorted(set(old) & set(new)):
            changed = [field for field in CONTENT_FIELDS if old[key].get(field) != new[key].get(field)]
            if changed:
                mismatches.append({"identity": key, "fields": changed})
        equal = not missing and not added and not mismatches
        all_equal = all_equal and equal
        split_results[split] = {
            "baseline_records": len(old),
            "complete_records": len(new),
            "missing": len(missing),
            "added": len(added),
            "content_mismatches": len(mismatches),
            "examples": {
                "missing": missing[:5],
                "added": added[:5],
                "content_mismatches": mismatches[:5],
            },
            "identical": equal,
        }

    test_records = complete["splits"]["test"]["records"]
    passed = all_equal and bool(test_records)
    return {
        "schema": "lost-and-found-conversion-stability/1",
        "baseline": {
            "path": str(baseline_path.resolve()),
            "sha256": sha256(baseline_path.resolve()),
        },
        "complete": {
            "path": str(complete_path.resolve()),
            "sha256": sha256(complete_path.resolve()),
        },
        "configuration_fields": list(CONFIG_FIELDS),
        "configuration_identical": configuration_equal,
        "splits": split_results,
        "official_test_records": len(test_records),
        "official_test_complete": complete.get("official_test_complete") is True,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prove train/val stability when a sealed LostAndFound conversion is extended with test"
    )
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--complete", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare_reports(args.baseline, args.complete)
    if not report["passed"]:
        raise SystemExit("conversion stability check failed")
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "passed": True,
        "train_records": report["splits"]["train"]["complete_records"],
        "val_records": report["splits"]["val"]["complete_records"],
        "test_records": report["official_test_records"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
