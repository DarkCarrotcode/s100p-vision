from __future__ import annotations

import unittest

from cleaner_vision.status import VisionStatus


class StatusTests(unittest.TestCase):
    def test_ready_requires_camera_model_and_no_error(self) -> None:
        status = VisionStatus(True, True, True, "model", 30.0, 20.0, 0, 10.0, None, 1)
        status.validate()

    def test_inconsistent_ready_is_rejected(self) -> None:
        status = VisionStatus(True, False, True, "model", 0.0, 0.0, 0, None, "no camera", 1)
        with self.assertRaisesRegex(ValueError, "ready"):
            status.validate()


if __name__ == "__main__":
    unittest.main()

