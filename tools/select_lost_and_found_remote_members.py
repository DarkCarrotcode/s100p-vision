from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tools.audit_lost_and_found import discover_records
from tools.extract_remote_zip_members import parse_central_directory


def select_members(labels_root: Path, directory_file: Path, source_split: str) -> dict:
    if source_split not in {"train", "test", "all"}:
        raise ValueError("source split must be train, test or all")
    directory_bytes = directory_file.read_bytes()
    members = parse_central_directory(directory_bytes)
    records = discover_records(labels_root)
    selected = []
    for record in records:
        if source_split != "all" and record["split"] != source_split:
            continue
        label_path = Path(record["label_ids"])
        filename = label_path.name.replace(
            "_gtCoarse_labelIds.png", "_leftImg8bit.png"
        )
        member_name = (
            f"leftImg8bit/{record['split']}/{record['location']}/{filename}"
        )
        if member_name not in members:
            raise ValueError(f"label has no matching image in central directory: {member_name}")
        member = members[member_name]
        selected.append(
            {
                "member": member_name,
                "sequence": record["sequence"],
                "compressed_size": member.compressed_size,
                "uncompressed_size": member.uncompressed_size,
                "crc32": f"{member.crc32:08x}",
            }
        )
    if not selected:
        raise ValueError("selection is empty")
    if len({row["member"] for row in selected}) != len(selected):
        raise ValueError("duplicate selected member")
    return {
        "schema": "lost-and-found-remote-member-selection/1",
        "source_split": source_split,
        "central_directory": str(directory_file.resolve()),
        "central_directory_sha256": hashlib.sha256(directory_bytes).hexdigest(),
        "central_directory_entries": len(members),
        "selected_members": len(selected),
        "selected_sequences": len({row["sequence"] for row in selected}),
        "compressed_bytes": sum(int(row["compressed_size"]) for row in selected),
        "uncompressed_bytes": sum(int(row["uncompressed_size"]) for row in selected),
        "records": selected,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select LostAndFound image members corresponding exactly to audited labels."
    )
    parser.add_argument("--labels-root", required=True, type=Path)
    parser.add_argument("--directory-file", required=True, type=Path)
    parser.add_argument("--source-split", choices=("train", "test", "all"), required=True)
    parser.add_argument("--member-file", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    report = select_members(
        args.labels_root.resolve(), args.directory_file.resolve(), args.source_split
    )
    args.member_file.parent.mkdir(parents=True, exist_ok=True)
    args.member_file.write_text(
        "\n".join(row["member"] for row in report["records"]) + "\n",
        encoding="utf-8",
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "records"}, indent=2
        )
    )


if __name__ == "__main__":
    main()
