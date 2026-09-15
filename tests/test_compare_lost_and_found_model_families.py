from __future__ import annotations

import pytest

from tools.compare_lost_and_found_model_families import decide_family, validate_comparable


POLICY = {
    "minimum_component_f1_gain_for_small": 0.02,
    "minimum_component_recall_gain_for_small": 0.03,
    "maximum_component_f1_loss_for_recall_promotion": 0.005,
}


def report(f1: float, recall: float) -> dict:
    return {
        "selected_metrics": {"components_iou_0_25": {"f1": f1, "recall": recall}},
        "dataset_sha256": "data",
        "conversion_report_sha256": "conversion",
        "image_size": 1024,
        "rectangular_batches": True,
        "component_evaluation_batch_size": 1,
    }


def test_promotes_small_for_material_f1_gain() -> None:
    selected, details = decide_family(report(0.90, 0.91), report(0.92, 0.91), POLICY)
    assert selected == "small"
    assert details["f1_promotion_passed"]


def test_promotes_small_for_recall_without_material_f1_loss() -> None:
    selected, details = decide_family(report(0.92, 0.90), report(0.916, 0.93), POLICY)
    assert selected == "small"
    assert details["recall_promotion_passed"]


def test_keeps_nano_for_marginal_gain() -> None:
    selected, details = decide_family(report(0.92, 0.90), report(0.93, 0.92), POLICY)
    assert selected == "nano"
    assert not details["f1_promotion_passed"]
    assert not details["recall_promotion_passed"]


def test_rejects_noncomparable_reports() -> None:
    nano = report(0.92, 0.90)
    small = report(0.94, 0.94)
    small["conversion_report_sha256"] = "other"
    with pytest.raises(ValueError, match="conversion_report_sha256"):
        validate_comparable(nano, small)
