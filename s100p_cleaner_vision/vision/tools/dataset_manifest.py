#!/usr/bin/env python3
"""Generate the filename-and-content manifest used by HBM dataset evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cleaner_vision.hbm_dataset_evaluation import IMAGE_SUFFIXES, directory_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="+")
    parser.add_argument("--labels", action="store_true")
    args = parser.parse_args()
    suffixes = {".txt"} if args.labels else IMAGE_SUFFIXES
    reports = []
    for raw in args.path:
        path = Path(raw).resolve()
        files = [item for item in path.iterdir() if item.is_file() and item.suffix.lower() in suffixes]
        reports.append(directory_manifest(path, files))
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
