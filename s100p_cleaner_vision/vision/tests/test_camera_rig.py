import json
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.camera_rig import CameraRigPreset


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "config" / "exeed_three_camera_rig_TEMPLATE_NOT_VALIDATED.json"
ROLE_BOUND = ROOT / "config" / "exeed_three_camera_rig_ROLE_BOUND_NOT_STREAM_VALIDATED_20260910.json"


class CameraRigPresetTests(unittest.TestCase):
    def test_operator_bound_four_camera_rig_includes_rear_but_is_not_qualified(self) -> None:
        path = ROOT / "config" / "exeed_four_camera_rig_ROLE_BOUND_NOT_STREAM_VALIDATED_20260910.json"
        rig = CameraRigPreset.from_file(path)
        self.assertEqual(rig.desired_roles, ("front_left", "front", "front_right", "rear"))
        self.assertEqual(len(rig.cameras), 4)
        rear = next(camera for camera in rig.cameras if camera.assigned_role == "rear")
        self.assertEqual(rear.part_number, "704001942AA")
        self.assertFalse(rear.capture_ready)
        self.assertFalse(rear.runtime_ready)

    def test_real_template_preserves_only_verified_direction(self) -> None:
        rig = CameraRigPreset.from_file(TEMPLATE)
        self.assertEqual(rig.desired_roles, ("front_left", "front", "front_right"))
        self.assertEqual(rig.cameras[0].part_number, "702000865AA")
        self.assertEqual(rig.cameras[0].assigned_role, "front_left")
        self.assertEqual(rig.unresolved_roles, ("front", "front_right"))
        self.assertFalse(rig.runtime_ready)
        self.assertEqual(rig.inference_size().width, 640)
        self.assertEqual(rig.inference_size("quality_960").height, 960)
        with self.assertRaisesRegex(RuntimeError, "not runtime-qualified"):
            rig.require_runtime_ready()

    def test_adjacent_part_numbers_cannot_be_silently_assigned(self) -> None:
        payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
        payload["cameras"][1]["assigned_role"] = "front"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rig.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "physical verification"):
                CameraRigPreset.from_file(path)

    def test_role_bound_rig_allows_symmetric_duplicate_part_numbers(self) -> None:
        rig = CameraRigPreset.from_file(ROLE_BOUND)
        self.assertEqual(
            [(camera.part_number, camera.assigned_role) for camera in rig.cameras],
            [
                ("702000865AA", "front_left"),
                ("704001945AA", "front"),
                ("702000865AA", "front_right"),
            ],
        )
        self.assertEqual(rig.unresolved_roles, ())
        self.assertFalse(rig.capture_ready)
        self.assertFalse(rig.runtime_ready)

    def test_duplicate_channel_ids_still_fail_closed(self) -> None:
        payload = json.loads(ROLE_BOUND.read_text(encoding="utf-8"))
        payload["cameras"][2]["channel_id"] = payload["cameras"][0]["channel_id"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rig.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "channel IDs must be unique"):
                CameraRigPreset.from_file(path)

    def test_unknown_fields_and_non_aspect_resize_fail_closed(self) -> None:
        payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
        payload["inference"]["stretch"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rig.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incomplete or unknown"):
                CameraRigPreset.from_file(path)
        payload = json.loads(TEMPLATE.read_text(encoding="utf-8"))
        payload["inference"]["preserve_aspect_ratio"] = False
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rig.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "preserve aspect ratio"):
                CameraRigPreset.from_file(path)


if __name__ == "__main__":
    unittest.main()
