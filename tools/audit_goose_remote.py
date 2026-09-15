from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import PurePosixPath


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a remote GOOSE ZIP using HTTP byte ranges without downloading the archive"
    )
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--insecure", action="store_true", help="Disable TLS verification only when explicitly required")
    args = parser.parse_args()

    try:
        from remotezip import RemoteZip
    except ImportError as error:
        raise SystemExit("remotezip is required: pip install remotezip") from error

    with RemoteZip(args.url, verify=not args.insecure) as archive:
        entries = [item for item in archive.infolist() if not item.is_dir()]
        label_entries = [item for item in entries if item.filename.endswith("_labelids.png")]
        image_entries = [
            item for item in entries
            if item.filename.endswith(("_windshield_vis.png", "_camera_left.png"))
        ]
        mapping_entry = next(
            (item for item in entries if PurePosixPath(item.filename).name == "goose_label_mapping.csv"),
            None,
        )
        mapping = []
        if mapping_entry is not None:
            text = archive.read(mapping_entry).decode("utf-8-sig")
            mapping = list(csv.DictReader(io.StringIO(text)))
        sequences = Counter(
            PurePosixPath(item.filename).parent.name for item in label_entries
        )
        report = {
            "url": args.url,
            "entry_count": len(entries),
            "image_count": len(image_entries),
            "label_id_count": len(label_entries),
            "compressed_bytes": sum(item.compress_size for item in entries),
            "label_id_compressed_bytes": sum(item.compress_size for item in label_entries),
            "sequence_count": len(sequences),
            "sequences": dict(sorted(sequences.items())),
            "mapping": mapping,
            "sample_images": [item.filename for item in image_entries[:5]],
            "sample_labels": [item.filename for item in label_entries[:5]],
            "method": "ZIP central directory and mapping only via HTTP Range; image and mask payloads were not downloaded",
        }
    from pathlib import Path

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in {"mapping", "sequences"}}, ensure_ascii=False, indent=2))
    leaves = [row for row in mapping if "leav" in " ".join(row.values()).lower()]
    print(json.dumps({"leaf_mapping_rows": leaves}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
