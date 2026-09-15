from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.evaluation import evaluate_records


def load(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate class-aware boxes with an explicit IoU criterion")
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--require", type=float, default=0.95, help="Required micro P/R/F1")
    args = parser.parse_args()
    result = evaluate_records(load(args.ground_truth), load(args.predictions), args.iou)
    result["passes_required_threshold"] = all(result["micro"][metric] >= args.require for metric in ("precision", "recall", "f1"))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passes_required_threshold"] else 2)


if __name__ == "__main__":
    main()
