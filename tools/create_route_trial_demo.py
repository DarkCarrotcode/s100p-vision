from __future__ import annotations

import json
from pathlib import Path

from sanitation_vision.route_trial_analysis import analyze_paired_route_trials


def main() -> None:
    output_dir = Path("output/route_trial_demo").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for index in range(10):
        baseline_energy = 100.0 + index
        pairs.append(
            {
                "pair_id": f"synthetic-pair-{index + 1:02d}",
                "order": "baseline_first" if index % 2 == 0 else "candidate_first",
                "baseline": {
                    "energy_wh": baseline_energy,
                    "duration_s": 100.0,
                    "path_length_m": 80.0,
                    "litter_coverage": 1.0,
                    "safety_passed": True,
                },
                "candidate": {
                    "energy_wh": baseline_energy * 0.90,
                    "duration_s": 90.0,
                    "path_length_m": 72.0,
                    "litter_coverage": 1.0,
                    "safety_passed": True,
                },
            }
        )
    trials = {
        "schema": "sanitation-paired-route-trials-input/1",
        "provenance": "synthetic arithmetic smoke test; not vehicle or BMS evidence",
        "pairs": pairs,
    }
    trials_path = output_dir / "trials.json"
    trials_path.write_text(json.dumps(trials, ensure_ascii=False, indent=2), encoding="utf-8")
    report = analyze_paired_route_trials(pairs, bootstrap_repetitions=5000, seed=42)
    report["provenance"] = trials["provenance"]
    report["input"] = str(trials_path)
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
