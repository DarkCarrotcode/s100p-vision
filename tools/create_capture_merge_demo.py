from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from tools.merge_vehicle_captures import merge_capture_manifests
from tools.prepare_vehicle_video import FINGERPRINT_SCHEMA, IMAGE_SCHEMA, dataset_fingerprint, sha256_file


def write_source(
    root: Path,
    *,
    image_id: str,
    content: bytes,
    group: str,
    session: str,
    route: str,
) -> Path:
    root.mkdir(parents=True, exist_ok=False)
    image = root / f"{image_id}.jpg"
    image.write_bytes(content)
    frame = {
        "image_id": image_id,
        "image": image.name,
        "capture_group": group,
        "capture_session": session,
        "capture_route": route,
        "camera_id": "front",
        "source_video_sha256": hashlib.sha256(f"raw-video-{image_id}".encode()).hexdigest(),
        "split": "unassigned",
        "conditions": ["day"],
        "width": 16,
        "height": 16,
        "frame_index": 0,
        "timestamp_s": 0.0,
        "sha256": sha256_file(image),
    }
    payload = {
        "schema": IMAGE_SCHEMA,
        "dataset_fingerprint_schema": FINGERPRINT_SCHEMA,
        "dataset_fingerprint_sha256": dataset_fingerprint([frame]),
        "capture": {"session": session, "route": route, "camera_id": "front"},
        "frames": [frame],
    }
    manifest = root / "dataset_manifest.json"
    manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def rejected(action: Any) -> str | None:
    try:
        action()
    except ValueError as error:
        return str(error)
    return None


def main() -> None:
    output = Path("output/capture_merge_demo_v1").resolve()
    report_path = output / "report.json"
    if output.exists():
        raise SystemExit(f"Refusing to overwrite capture merge demo: {output}")
    source_root = output / "sources"
    first = write_source(
        source_root / "day1_route1",
        image_id="frame-a",
        content=b"fixture-image-a",
        group="day1-route1-video1",
        session="day1",
        route="route1",
    )
    second = write_source(
        source_root / "day2_route2",
        image_id="frame-b",
        content=b"fixture-image-b",
        group="day2-route2-video1",
        session="day2",
        route="route2",
    )
    merged = merge_capture_manifests([first, second], output / "merged")

    with tempfile.TemporaryDirectory() as temporary:
        fault_root = Path(temporary)
        duplicate_first = write_source(
            fault_root / "duplicate1", image_id="a", content=b"same", group="g1", session="s1", route="r1"
        )
        duplicate_second = write_source(
            fault_root / "duplicate2", image_id="b", content=b"same", group="g2", session="s2", route="r2"
        )
        duplicate_reason = rejected(
            lambda: merge_capture_manifests([duplicate_first, duplicate_second], fault_root / "duplicate-output")
        )

        tampered_first = write_source(
            fault_root / "tamper1", image_id="c", content=b"c", group="g3", session="s3", route="r3"
        )
        tampered_second = write_source(
            fault_root / "tamper2", image_id="d", content=b"d", group="g4", session="s4", route="r4"
        )
        tampered_payload = json.loads(tampered_first.read_text(encoding="utf-8"))
        tampered_payload["frames"][0]["capture_route"] = "changed-after-fingerprint"
        tampered_first.write_text(json.dumps(tampered_payload), encoding="utf-8")
        tamper_reason = rejected(
            lambda: merge_capture_manifests([tampered_first, tampered_second], fault_root / "tamper-output")
        )

    merged_manifest = output / "merged" / "dataset_manifest.json"
    report = {
        "schema": "sanitation-capture-merge-demo/1",
        "evidence_scope": "fixture",
        "merged": {
            "manifest": str(merged_manifest),
            "manifest_sha256": sha256_file(merged_manifest),
            "frames": len(merged["frames"]),
            "capture_groups": len(merged["videos"]),
            "sessions": merged["capture"]["sessions"],
            "routes": merged["capture"]["routes"],
            "fingerprint_schema": merged["dataset_fingerprint_schema"],
            "fingerprint": merged["dataset_fingerprint_sha256"],
            "copied_frames_hash_verified": all(
                sha256_file(output / "merged" / frame["image"]) == frame["sha256"]
                for frame in merged["frames"]
            ),
        },
        "faults": {
            "duplicate_image_content": {"rejected": duplicate_reason is not None, "reason": duplicate_reason},
            "route_changed_after_fingerprint": {"rejected": tamper_reason is not None, "reason": tamper_reason},
        },
        "checks": {
            "two_independent_groups_preserved": len(merged["videos"]) == 2,
            "two_sessions_preserved": merged["capture"]["sessions"] == ["day1", "day2"],
            "two_routes_preserved": merged["capture"]["routes"] == ["route1", "route2"],
            "copied_frames_hash_verified": all(
                sha256_file(output / "merged" / frame["image"]) == frame["sha256"]
                for frame in merged["frames"]
            ),
            "duplicate_content_rejected": duplicate_reason is not None and "duplicate image content" in duplicate_reason,
            "tampered_provenance_rejected": tamper_reason is not None and "fingerprint does not match" in tamper_reason,
        },
        "scope": "Fixture provenance/merge regression; it is not target-camera diversity or accuracy evidence.",
    }
    report["passed"] = all(report["checks"].values())
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
