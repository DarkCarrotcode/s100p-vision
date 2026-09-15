from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic synthetic motion-safety measurements")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    rows = []
    for index in range(100):
        x = index * 0.1
        rows.append({
            "type": "localization", "sample_id": f"loc-{index:03d}",
            "reference_xy_m": [x, 0.0], "estimate_xy_m": [x + 0.03, 0.04],
        })
        rows.append({
            "type": "tracking", "sample_id": f"track-{index:03d}",
            "run_id": f"run-{index % 5}",
            "reference_segment_xy_m": [[0.0, 0.0], [20.0, 0.0]],
            "actual_xy_m": [x, 0.06],
        })
    for index in range(10):
        rows.append({
            "type": "dynamic_response", "trial_id": f"stop-{index:02d}",
            "maximum_dynamic_obstacle_speed_mps": 1.5,
            "obstacle_age_s": 0.18,
            "reaction_time_s": 0.12,
            "braking_time_s": 0.30,
            "vehicle_stop_distance_m": 0.35,
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

