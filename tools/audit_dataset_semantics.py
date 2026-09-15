from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sanitation_vision.ontology import validate_alignment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fail-closed audit of a source dataset class against a sanitation target ontology"
    )
    parser.add_argument("--target", required=True, type=Path)
    parser.add_argument("--alignment", required=True, type=Path)
    parser.add_argument("--required-use", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--require-qualified",
        action="store_true",
        help="Exit non-zero unless the reviewed source is qualified for the requested use",
    )
    args = parser.parse_args()

    report = validate_alignment(
        args.target,
        args.alignment,
        required_use=args.required_use,
    )
    encoded = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        output = args.output.resolve()
        if output.exists():
            raise SystemExit(f"refusing to overwrite semantic audit report: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    if args.require_qualified and not report["qualified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
