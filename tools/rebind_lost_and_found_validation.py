from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.resolve().read_text(encoding="utf-8"))


def rebind(
    validation_path: Path,
    stability_path: Path,
    complete_conversion_path: Path,
) -> dict:
    validation = load(validation_path)
    stability = load(stability_path)
    complete = load(complete_conversion_path)
    if validation.get("schema") != "lost-and-found-candidate-evaluation/1":
        raise ValueError("validation report schema mismatch")
    if validation.get("split") != "val" or validation.get("threshold_selected_on_this_split") is not True:
        raise ValueError("source is not a frozen validation selection report")
    if stability.get("schema") != "lost-and-found-conversion-stability/1" or stability.get("passed") is not True:
        raise ValueError("conversion stability evidence did not pass")
    if sha256(Path(stability["baseline"]["path"])) != stability["baseline"]["sha256"]:
        raise ValueError("stability baseline report hash drift")
    if sha256(Path(stability["complete"]["path"])) != stability["complete"]["sha256"]:
        raise ValueError("stability complete report hash drift")
    if validation.get("conversion_report_sha256") != stability["baseline"]["sha256"]:
        raise ValueError("validation report is not bound to the stability baseline")
    if complete_conversion_path.resolve() != Path(stability["complete"]["path"]).resolve():
        raise ValueError("requested complete conversion differs from stability evidence")
    if sha256(complete_conversion_path.resolve()) != stability["complete"]["sha256"]:
        raise ValueError("complete conversion hash mismatch")
    if complete.get("official_test_complete") is not True:
        raise ValueError("complete conversion has not opened official test")
    val_records = complete["splits"]["val"]["records"]
    if len(val_records) != validation.get("images"):
        raise ValueError("validation image count changed")
    if len({row["sequence"] for row in val_records}) != validation.get("sequences"):
        raise ValueError("validation sequence count changed")
    split_evidence = stability.get("splits", {})
    if any(split_evidence.get(split, {}).get("identical") is not True for split in ("train", "val")):
        raise ValueError("train/val contents are not identical")

    rebound = deepcopy(validation)
    rebound["conversion_report"] = str(complete_conversion_path.resolve())
    rebound["conversion_report_sha256"] = sha256(complete_conversion_path.resolve())
    rebound["validation_evidence_method"] = "content_identity_rebind_without_new_inference"
    rebound["source_validation_report"] = str(validation_path.resolve())
    rebound["source_validation_report_sha256"] = sha256(validation_path.resolve())
    rebound["conversion_stability_report"] = str(stability_path.resolve())
    rebound["conversion_stability_report_sha256"] = sha256(stability_path.resolve())
    rebound["rebind_statement"] = (
        "Predictions and metrics are reused because the stability report proves every train/val "
        "source image, source mask, converted image, and converted label has identical SHA-256. "
        "No model inference or threshold selection was rerun after the official test images were added."
    )
    rebound["official_test_evaluated"] = False
    return rebound


def main() -> None:
    parser = argparse.ArgumentParser(description="Hash-rebind frozen LostAndFound val evidence to a complete conversion")
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--stability", required=True, type=Path)
    parser.add_argument("--complete-conversion", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = rebind(args.validation, args.stability, args.complete_conversion)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "model_sha256": result["model_sha256"],
        "conversion_report_sha256": result["conversion_report_sha256"],
        "threshold": result["selected"]["threshold"],
        "validation_evidence_method": result["validation_evidence_method"],
        "official_test_evaluated": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
