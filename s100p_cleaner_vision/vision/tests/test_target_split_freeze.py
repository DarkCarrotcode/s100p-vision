from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from cleaner_vision.target_capture_manifest import (
    TARGET_CAPTURE_SCHEMA,
    TARGET_FINGERPRINT_SCHEMA,
    dataset_fingerprint,
)
from cleaner_vision.target_split_freeze import (
    PROPOSAL_SCHEMA,
    build_frozen_manifest,
    freeze_from_files,
)


def _fixture() -> tuple[dict, dict]:
    assignments: dict[str, str] = {}
    frames = []
    videos = []
    specs = []
    for index in range(16):
        group = f"group-{index:02d}"
        split = "test" if index < 10 else "val" if index < 13 else "train"
        assignments[group] = split
        session = f"session-{index % 3}"
        route = f"route-{index % 3}"
        source_hash = hashlib.sha256(f"video:{group}".encode()).hexdigest()
        videos.append({
            "capture_group": group,
            "capture_session": session,
            "capture_route": route,
            "camera_id": "exeed_three_camera",
            "source_sha256": source_hash,
            "split": "unassigned",
            "selected_count": 100,
        })
        for frame_index in range(100):
            image_id = f"{group}-{frame_index:03d}"
            image_hash = hashlib.sha256(f"image:{image_id}".encode()).hexdigest()
            frames.append({
                "image_id": image_id,
                "image": f"frames/{image_id}.jpg",
                "capture_group": group,
                "capture_session": session,
                "capture_route": route,
                "camera_id": "exeed_three_camera",
                "physical_camera_role": ("front_left", "front", "front_right")[
                    frame_index % 3
                ],
                "channel_id": f"channel-{frame_index % 3}",
                "part_number": "704001945AA" if frame_index % 3 == 1 else "702000865AA",
                "source_video_sha256": source_hash,
                "split": "unassigned",
                "conditions": ["backlight", "wet", "leaf_pile", "shadow"],
                "width": 1920,
                "height": 1536,
                "frame_index": frame_index,
                "timestamp_s": frame_index / 2.0,
                "capture_monotonic_ns": index * 100_000_000_000 + frame_index,
                "pairing_skew_ms": 2.0,
                "sha256": image_hash,
            })
        specs.append(group)
    capture = {
        "schema": TARGET_CAPTURE_SCHEMA,
        "created_utc": "2026-09-10T00:00:00+00:00",
        "manifest_kind": "merged_synchronized_three_camera_target_capture",
        "capture": {
            "session": "multiple",
            "route": "multiple",
            "camera_id": "exeed_three_camera",
            "camera_roles": ["front_left", "front", "front_right"],
            "conditions": ["backlight", "wet", "leaf_pile", "shadow"],
        },
        "split_policy": {"name": "unassigned", "invariant": "group atomic"},
        "dataset_fingerprint_schema": TARGET_FINGERPRINT_SCHEMA,
        "source_capture": {},
        "videos": videos,
        "frames": frames,
        "warnings": [],
    }
    capture["dataset_fingerprint_sha256"] = dataset_fingerprint(frames)
    proposal = {
        "schema": PROPOSAL_SCHEMA,
        "policy": {
            "image_or_annotation_content_used": False,
            "proposal_is_frozen_split": False,
        },
        "source": {
            "dataset_fingerprint_schema": TARGET_FINGERPRINT_SCHEMA,
            "dataset_fingerprint_sha256": capture["dataset_fingerprint_sha256"],
        },
        "group_splits": assignments,
        "proposal_ready_for_human_review": True,
        "target_vehicle_qualified": False,
        "motion_authorized": False,
    }
    return capture, proposal


class TargetSplitFreezeTests(unittest.TestCase):
    def test_freezes_every_group_and_recomputes_lineage(self) -> None:
        capture, proposal = _fixture()
        result = build_frozen_manifest(
            capture, proposal, reviewer="operator",
            capture_sha256="a" * 64, proposal_sha256="b" * 64,
        )
        self.assertTrue(result["split_policy"]["frozen"])
        self.assertTrue(result["frozen_split"]["test_metadata_coverage"]["passed"])
        self.assertNotEqual(
            result["dataset_fingerprint_sha256"], capture["dataset_fingerprint_sha256"]
        )
        self.assertEqual(
            result["dataset_fingerprint_sha256"], dataset_fingerprint(result["frames"])
        )
        by_group = {}
        for frame in result["frames"]:
            by_group.setdefault(frame["capture_group"], set()).add(frame["split"])
        self.assertTrue(all(len(value) == 1 for value in by_group.values()))
        self.assertFalse(result["frozen_split"]["target_vehicle_accuracy_qualified"])
        self.assertFalse(result["frozen_split"]["motion_authorized"])

    def test_rejects_tampered_fingerprint_and_proposal_lineage(self) -> None:
        capture, proposal = _fixture()
        capture["frames"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint changed"):
            build_frozen_manifest(
                capture, proposal, reviewer="operator",
                capture_sha256="a" * 64, proposal_sha256="b" * 64,
            )
        capture, proposal = _fixture()
        proposal["source"]["dataset_fingerprint_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "does not bind"):
            build_frozen_manifest(
                capture, proposal, reviewer="operator",
                capture_sha256="a" * 64, proposal_sha256="b" * 64,
            )

    def test_rejects_group_leakage_and_preassigned_source(self) -> None:
        capture, proposal = _fixture()
        proposal["group_splits"].pop("group-00")
        with self.assertRaisesRegex(ValueError, "every capture group"):
            build_frozen_manifest(
                capture, proposal, reviewer="operator",
                capture_sha256="a" * 64, proposal_sha256="b" * 64,
            )
        capture, proposal = _fixture()
        capture["frames"][0]["split"] = "test"
        capture["dataset_fingerprint_sha256"] = dataset_fingerprint(capture["frames"])
        proposal["source"]["dataset_fingerprint_sha256"] = capture[
            "dataset_fingerprint_sha256"
        ]
        with self.assertRaisesRegex(ValueError, "unassigned source"):
            build_frozen_manifest(
                capture, proposal, reviewer="operator",
                capture_sha256="a" * 64, proposal_sha256="b" * 64,
            )

    def test_recomputes_metadata_gates_instead_of_trusting_proposal(self) -> None:
        capture, proposal = _fixture()
        for group in list(proposal["group_splits"]):
            proposal["group_splits"][group] = (
                "test" if group == "group-00" else
                "val" if group == "group-01" else "train"
            )
        with self.assertRaisesRegex(ValueError, "metadata gates failed"):
            build_frozen_manifest(
                capture, proposal, reviewer="operator",
                capture_sha256="a" * 64, proposal_sha256="b" * 64,
            )

    def test_reviewer_and_false_claims_are_mandatory(self) -> None:
        capture, proposal = _fixture()
        with self.assertRaisesRegex(ValueError, "reviewer"):
            build_frozen_manifest(
                capture, proposal, reviewer="",
                capture_sha256="a" * 64, proposal_sha256="b" * 64,
            )
        proposal["motion_authorized"] = True
        with self.assertRaisesRegex(ValueError, "forbidden motion"):
            build_frozen_manifest(
                capture, proposal, reviewer="operator",
                capture_sha256="a" * 64, proposal_sha256="b" * 64,
            )

    def test_file_output_is_immutable(self) -> None:
        capture, proposal = _fixture()
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            capture_path = directory / "capture.json"
            proposal_path = directory / "proposal.json"
            output = directory / "frozen.json"
            capture_path.write_text(json.dumps(capture), encoding="utf-8")
            proposal_path.write_text(json.dumps(proposal), encoding="utf-8")
            freeze_from_files(
                capture_path, proposal_path, output, reviewer="operator"
            )
            self.assertTrue(output.exists())
            with self.assertRaisesRegex(FileExistsError, "immutable"):
                freeze_from_files(
                    capture_path, proposal_path, output, reviewer="operator"
                )


if __name__ == "__main__":
    unittest.main()
