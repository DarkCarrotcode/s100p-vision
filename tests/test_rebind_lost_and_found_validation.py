import hashlib
import json
from pathlib import Path

import pytest

from tools.rebind_lost_and_found_validation import rebind


def write(path: Path, value: dict) -> Path:
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_files(tmp_path: Path) -> tuple[Path, Path, Path]:
    baseline = write(tmp_path / "baseline.json", {"schema": "lost-and-found-yolo-conversion/1"})
    complete = write(tmp_path / "complete.json", {
        "schema": "lost-and-found-yolo-conversion/1",
        "official_test_complete": True,
        "splits": {"val": {"records": [
            {"sequence": "s1"}, {"sequence": "s2"}
        ]}},
    })
    validation = write(tmp_path / "validation.json", {
        "schema": "lost-and-found-candidate-evaluation/1",
        "split": "val",
        "threshold_selected_on_this_split": True,
        "model_sha256": "model",
        "conversion_report_sha256": digest(baseline),
        "images": 2,
        "sequences": 2,
        "selected": {"threshold": 0.3},
    })
    stability = write(tmp_path / "stability.json", {
        "schema": "lost-and-found-conversion-stability/1",
        "passed": True,
        "baseline": {"path": str(baseline), "sha256": digest(baseline)},
        "complete": {"path": str(complete), "sha256": digest(complete)},
        "splits": {"train": {"identical": True}, "val": {"identical": True}},
    })
    return validation, stability, complete


def test_rebind_updates_only_conversion_identity_and_provenance(tmp_path: Path) -> None:
    validation, stability, complete = fixture_files(tmp_path)
    result = rebind(validation, stability, complete)
    assert result["conversion_report_sha256"] == digest(complete)
    assert result["selected"]["threshold"] == 0.3
    assert result["validation_evidence_method"] == "content_identity_rebind_without_new_inference"
    assert result["official_test_evaluated"] is False


def test_rebind_rejects_nonidentical_validation(tmp_path: Path) -> None:
    validation, stability, complete = fixture_files(tmp_path)
    value = json.loads(stability.read_text())
    value["splits"]["val"]["identical"] = False
    write(stability, value)
    with pytest.raises(ValueError, match="stability complete report hash drift|contents are not identical"):
        rebind(validation, stability, complete)


def test_rebind_rejects_wrong_source_conversion(tmp_path: Path) -> None:
    validation, stability, complete = fixture_files(tmp_path)
    value = json.loads(validation.read_text())
    value["conversion_report_sha256"] = "wrong"
    write(validation, value)
    with pytest.raises(ValueError, match="not bound"):
        rebind(validation, stability, complete)
