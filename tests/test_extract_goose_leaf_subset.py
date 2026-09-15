from __future__ import annotations

import unittest
import io
import zipfile

from tools.extract_goose_leaf_subset import (
    decode_zip_member_blob,
    image_name_for_label,
    interleave_by_sequence,
    leaf_label_id,
    matching_image_name_for_label,
)


class _Entry:
    def __init__(self, filename: str):
        self.filename = filename


class ExtractGooseLeafSubsetTests(unittest.TestCase):
    def test_maps_mask_to_matching_windshield_image(self) -> None:
        label = "labels/train/seq/seq__001_123_labelids.png"
        self.assertEqual(
            image_name_for_label(label),
            "images/train/seq/seq__001_123_windshield_vis.png",
        )

    def test_maps_goose_ex_mask_to_left_camera_image(self) -> None:
        label = "gooseEx/labels/val/alice_scenario02/frame_labelids.png"
        image = "gooseEx/images/val/alice_scenario02/frame_camera_left.png"
        self.assertEqual(
            matching_image_name_for_label(label, {image: object()}), image
        )

    def test_maps_goose_ex_spot_mask_to_realsense_image(self) -> None:
        label = "gooseEx/labels/val/spot_scenario03/frame_labelids.png"
        image = "gooseEx/images/val/spot_scenario03/frame_realsense.png"
        self.assertEqual(
            matching_image_name_for_label(label, {image: object()}), image
        )

    def test_maps_unseen_official_sensor_suffix_by_exact_frame_prefix(self) -> None:
        label = "gooseEx/labels/val/spot_scenario07/frame_labelids.png"
        image = "gooseEx/images/val/spot_scenario07/frame_front.png"
        unrelated = "gooseEx/images/val/spot_scenario07/another_front.png"
        self.assertEqual(
            matching_image_name_for_label(
                label, {image: object(), unrelated: object()}
            ),
            image,
        )

    def test_rejects_ambiguous_visible_camera_member(self) -> None:
        label = "labels/val/sequence/frame_labelids.png"
        windshield = "images/val/sequence/frame_windshield_vis.png"
        left = "images/val/sequence/frame_camera_left.png"
        with self.assertRaisesRegex(ValueError, "exactly one"):
            matching_image_name_for_label(
                label, {windshield: object(), left: object()}
            )

    def test_reads_leaf_id_from_mapping(self) -> None:
        mapping = [
            {"class_name": "undefined", "label_key": "0"},
            {"class_name": "leaves", "label_key": "5"},
        ]
        self.assertEqual(leaf_label_id(mapping), 5)

    def test_interleaves_sequences(self) -> None:
        entries = [
            _Entry("labels/train/a/a_2_labelids.png"),
            _Entry("labels/train/a/a_1_labelids.png"),
            _Entry("labels/train/b/b_1_labelids.png"),
        ]
        ordered = [entry.filename for entry in interleave_by_sequence(entries)]
        self.assertEqual(ordered, [
            "labels/train/a/a_1_labelids.png",
            "labels/train/b/b_1_labelids.png",
            "labels/train/a/a_2_labelids.png",
        ])

    def test_spreads_early_scan_across_long_sequence_timeline(self) -> None:
        entries = [
            _Entry(f"labels/train/a/a_{index:02d}_labelids.png")
            for index in range(8)
        ]
        ordered = [entry.filename for entry in interleave_by_sequence(entries)]
        early = [int(name.rsplit("_", 2)[1]) for name in ordered[:4]]
        self.assertEqual(len(ordered), 8)
        self.assertEqual(len(set(ordered)), 8)
        self.assertGreaterEqual(max(early) - min(early), 5)
        self.assertNotEqual(early[0], 0)

    def test_decodes_crc_checked_ranged_zip_member(self) -> None:
        for compression in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", compression=compression) as archive:
                archive.writestr("nested/sample.bin", b"sanitation" * 100)
            payload = buffer.getvalue()
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                member = archive.getinfo("nested/sample.bin")
                blob = payload[member.header_offset : archive.start_dir]
            self.assertEqual(
                decode_zip_member_blob(member, blob), b"sanitation" * 100
            )

    def test_ranged_zip_member_rejects_truncation(self) -> None:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("sample.bin", b"leaf" * 100)
        payload = buffer.getvalue()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            member = archive.getinfo("sample.bin")
            blob = payload[member.header_offset : archive.start_dir]
        with self.assertRaisesRegex(ValueError, "truncated"):
            decode_zip_member_blob(member, blob[:-5])


if __name__ == "__main__":
    unittest.main()
