from __future__ import annotations

import json
import math
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.energy_calibration import fit_energy_model, parse_trial


TRUE = {
    "drive_energy_wh_per_m": 0.42,
    "turn_energy_wh_per_rad": 0.16,
    "idle_power_w": 32.0,
    "cleaner_power_w": 145.0,
}


def make(identifier: str, distance_m: float, turn_deg: float, duration_s: float, cleaning_duration_s: float) -> dict:
    energy_wh = (
        TRUE["drive_energy_wh_per_m"] * distance_m
        + TRUE["turn_energy_wh_per_rad"] * math.radians(abs(turn_deg))
        + TRUE["idle_power_w"] * duration_s / 3600.0
        + TRUE["cleaner_power_w"] * cleaning_duration_s / 3600.0
    )
    return {
        "trial_id": identifier,
        "distance_m": distance_m,
        "turn_deg": turn_deg,
        "duration_s": duration_s,
        "cleaning_duration_s": cleaning_duration_s,
        "energy_wh": energy_wh,
    }


def main() -> None:
    output = Path("output/energy_calibration_demo").resolve()
    output.mkdir(parents=True, exist_ok=True)
    calibration_rows = [
        make("c-idle-30", 0, 0, 30, 0), make("c-idle-60", 0, 0, 60, 0),
        make("c-drive-10", 10, 0, 12, 0), make("c-drive-20", 20, 0, 22, 0),
        make("c-turn-90", 0, 90, 4, 0), make("c-turn-180", 0, 180, 7, 0),
        make("c-clean-20", 0, 0, 20, 20), make("c-mixed", 5, 45, 15, 8),
    ]
    validation_rows = [
        make("v0", 8, 30, 14, 4), make("v1", 15, 120, 24, 10),
        make("v2", 2, 270, 12, 0), make("v3", 0, 0, 45, 25),
    ]
    (output / "calibration_trials.json").write_text(json.dumps({"trials": calibration_rows}, indent=2), encoding="utf-8")
    (output / "validation_trials.json").write_text(json.dumps({"trials": validation_rows}, indent=2), encoding="utf-8")
    report = fit_energy_model(
        [parse_trial(row) for row in calibration_rows],
        [parse_trial(row) for row in validation_rows],
    )
    report["known_synthetic_coefficients"] = TRUE
    report["warning"] = "Synthetic arithmetic regression only; these coefficients are not vehicle measurements."
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["qualified"] else 2)


if __name__ == "__main__":
    main()
