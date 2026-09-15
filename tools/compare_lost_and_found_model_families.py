from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decide_family(nano: dict, small: dict, policy: dict) -> tuple[str, dict]:
    nano_metrics = nano["selected_metrics"]["components_iou_0_25"]
    small_metrics = small["selected_metrics"]["components_iou_0_25"]
    f1_gain = float(small_metrics["f1"]) - float(nano_metrics["f1"])
    recall_gain = float(small_metrics["recall"]) - float(nano_metrics["recall"])
    f1_promotion = f1_gain >= float(policy["minimum_component_f1_gain_for_small"])
    recall_promotion = (
        recall_gain >= float(policy["minimum_component_recall_gain_for_small"])
        and f1_gain >= -float(policy["maximum_component_f1_loss_for_recall_promotion"])
    )
    selected = "small" if f1_promotion or recall_promotion else "nano"
    return selected, {
        "component_f1_gain_small_minus_nano": f1_gain,
        "component_recall_gain_small_minus_nano": recall_gain,
        "f1_promotion_passed": f1_promotion,
        "recall_promotion_passed": recall_promotion,
    }


def validate_comparable(nano: dict, small: dict) -> None:
    required_equal = (
        "dataset_sha256",
        "conversion_report_sha256",
        "image_size",
        "rectangular_batches",
        "component_evaluation_batch_size",
    )
    mismatches = [key for key in required_equal if nano.get(key) != small.get(key)]
    if mismatches:
        raise ValueError(f"candidate reports are not comparable: {', '.join(mismatches)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the pre-registered nano-versus-small LostAndFound promotion rule"
    )
    parser.add_argument("--nano", required=True)
    parser.add_argument("--small", required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    nano_path = Path(args.nano).resolve()
    small_path = Path(args.small).resolve()
    experiment_path = Path(args.experiment).resolve()
    nano = json.loads(nano_path.read_text(encoding="utf-8"))
    small = json.loads(small_path.read_text(encoding="utf-8"))
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    validate_comparable(nano, small)
    policy = experiment["family_selection"]
    selected, decision = decide_family(nano, small, policy)
    chosen = nano if selected == "nano" else small

    report = {
        "schema": "lost-and-found-model-family-selection/1",
        "selection_split": "derived sequence-independent validation only",
        "official_test_opened": False,
        "policy_frozen_before_small_checkpoint_evaluation": bool(
            policy["frozen_before_small_checkpoint_evaluation"]
        ),
        "policy": policy,
        "nano_report": str(nano_path),
        "nano_report_sha256": sha256(nano_path),
        "small_report": str(small_path),
        "small_report_sha256": sha256(small_path),
        "experiment": str(experiment_path),
        "experiment_sha256": sha256(experiment_path),
        "decision": decision,
        "selected_family": selected,
        "selected_model": chosen["selected_model"],
        "selected_model_sha256": chosen["selected_model_sha256"],
        "selected_threshold": chosen["selected_threshold"],
        "eligibility": {
            "commercial_training_or_deployment": False,
            "target_vehicle_deployment": False,
            "motion_authorized": False,
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
