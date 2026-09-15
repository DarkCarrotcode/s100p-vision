from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


EPOCH_CHECKPOINT = re.compile(r"^epoch(\d+)\.pt$")


def parse_domain(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("domain must be NAME=DATASET_YAML")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("domain must be NAME=DATASET_YAML")
    return name.strip(), Path(path.strip()).resolve()


def domain_summary(values: dict[str, dict]) -> dict[str, float]:
    scores = [float(metrics["map50_95"]) for metrics in values.values()]
    if not scores:
        raise ValueError("at least one domain metric is required")
    harmonic = len(scores) / sum(1.0 / max(score, 1e-12) for score in scores)
    return {
        "minimum_map50_95": min(scores),
        "harmonic_mean_map50_95": harmonic,
        "macro_mean_map50_95": sum(scores) / len(scores),
    }


def select_candidate(candidates: list[dict]) -> dict:
    if not candidates:
        raise ValueError("at least one checkpoint candidate is required")
    return max(
        candidates,
        key=lambda item: (
            item["aggregate"]["minimum_map50_95"],
            item["aggregate"]["harmonic_mean_map50_95"],
            item["aggregate"]["macro_mean_map50_95"],
            item["model"],
        ),
    )


def select_with_strict_baseline(
    candidates: list[dict], baseline_model: str | None
) -> tuple[dict, dict | None]:
    """Keep the baseline unless a challenger strictly improves the primary score."""
    if baseline_model is None:
        return select_candidate(candidates), None
    baseline_matches = [item for item in candidates if item["model"] == baseline_model]
    if len(baseline_matches) != 1:
        raise ValueError("baseline model must appear exactly once among evaluated candidates")
    baseline = baseline_matches[0]
    challengers = [item for item in candidates if item["model"] != baseline_model]
    if not challengers:
        return baseline, {
            "baseline_model": baseline_model,
            "best_challenger_model": None,
            "strict_primary_improvement": False,
            "baseline_retained": True,
        }
    best_challenger = select_candidate(challengers)
    baseline_primary = float(baseline["aggregate"]["minimum_map50_95"])
    challenger_primary = float(best_challenger["aggregate"]["minimum_map50_95"])
    improved = challenger_primary > baseline_primary
    return (best_challenger if improved else baseline), {
        "baseline_model": baseline_model,
        "baseline_minimum_map50_95": baseline_primary,
        "best_challenger_model": best_challenger["model"],
        "best_challenger_minimum_map50_95": challenger_primary,
        "strict_primary_improvement": improved,
        "baseline_retained": not improved,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_candidates(
    explicit: list[Path] | None,
    candidate_dir: Path | None,
) -> list[Path]:
    candidates = [path.resolve() for path in (explicit or [])]
    if candidate_dir is not None:
        directory = candidate_dir.resolve()
        if not directory.is_dir():
            raise ValueError(f"candidate directory does not exist: {directory}")
        discovered: list[tuple[int, Path]] = []
        for path in directory.glob("epoch*.pt"):
            match = EPOCH_CHECKPOINT.fullmatch(path.name)
            if match is not None:
                discovered.append((int(match.group(1)), path.resolve()))
        candidates.extend(path for _, path in sorted(discovered))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    if not unique:
        raise ValueError("at least one --candidate or --candidate-dir epoch checkpoint is required")
    return unique


def build_selection_report(
    candidate_results: list[dict],
    domains: dict[str, Path],
    baseline_model: str | None = None,
) -> dict:
    selected, baseline_comparison = select_with_strict_baseline(
        candidate_results, baseline_model
    )
    if baseline_model is None:
        selection_rule = (
            "maximize minimum per-domain validation mAP50-95, then harmonic mean, "
            "then macro mean; test sets are not used"
        )
    else:
        selection_rule = (
            "retain the explicit baseline unless the best challenger strictly improves "
            "minimum per-domain validation mAP50-95; challenger ties use harmonic then "
            "macro mean; test sets are not used"
        )
    return {
        "schema": "sanitation-cross-domain-checkpoint-selection/1",
        "selection_split": "val",
        "selection_rule": selection_rule,
        "domain_inputs": {
            name: {
                "dataset_yaml": path.as_posix(),
                "dataset_yaml_sha256": file_sha256(path),
            }
            for name, path in domains.items()
        },
        "selected_model": selected["model"],
        "selected_sha256": selected["sha256"],
        "selected_domains": selected["domains"],
        "selected_aggregate": selected["aggregate"],
        "baseline_comparison": baseline_comparison,
        "candidates": candidate_results,
        "qualification": {
            "public_validation_candidate": True,
            "target_vehicle_accuracy": "not_run",
            "authorized_for_autonomous_cleaning": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Select a checkpoint without allowing any source domain to collapse")
    parser.add_argument("--candidate", action="append", type=Path)
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Existing model retained unless a challenger strictly improves the primary score",
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        help="Weights directory scanned for exact epoch<N>.pt files; best.pt/last.pt are excluded",
    )
    parser.add_argument("--domain", action="append", required=True, type=parse_domain)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import YOLO

    domains = dict(args.domain)
    if len(domains) != len(args.domain):
        raise SystemExit("domain names must be unique")
    try:
        explicit_candidates = list(args.candidate or [])
        baseline_path = args.baseline.resolve() if args.baseline is not None else None
        if baseline_path is not None:
            explicit_candidates.append(baseline_path)
        candidates = discover_candidates(explicit_candidates, args.candidate_dir)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    candidate_results = []
    for candidate in candidates:
        model_path = candidate.resolve()
        if not model_path.is_file():
            raise SystemExit(f"checkpoint does not exist: {model_path}")
        model = YOLO(str(model_path))
        values = {}
        for domain_name, dataset_yaml in domains.items():
            result = model.val(
                data=str(dataset_yaml), split="val", imgsz=args.image_size,
                batch=args.batch, device=args.device, plots=False,
                save_json=False, verbose=False,
            )
            values[domain_name] = {
                "precision": float(result.box.mp),
                "recall": float(result.box.mr),
                "map50": float(result.box.map50),
                "map50_95": float(result.box.map),
            }
        candidate_results.append({
            "model": model_path.as_posix(),
            "sha256": file_sha256(model_path),
            "domains": values,
            "aggregate": domain_summary(values),
        })
    report = build_selection_report(
        candidate_results,
        domains,
        baseline_model=baseline_path.as_posix() if baseline_path is not None else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
