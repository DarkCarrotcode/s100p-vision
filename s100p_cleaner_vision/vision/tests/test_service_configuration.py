import os
import unittest
from unittest.mock import patch

from cleaner_vision.service import _integer_range


class ServiceConfigurationTests(unittest.TestCase):
    def test_integer_range_uses_training_consistent_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                _integer_range("CLEANER_VISION_LETTERBOX_PAD_VALUE", 114, 0, 255),
                114,
            )

    def test_integer_range_rejects_invalid_values(self) -> None:
        with patch.dict(
            os.environ, {"CLEANER_VISION_LETTERBOX_PAD_VALUE": "256"}, clear=True
        ):
            with self.assertRaisesRegex(RuntimeError, r"\[0, 255\]"):
                _integer_range(
                    "CLEANER_VISION_LETTERBOX_PAD_VALUE", 114, 0, 255
                )
        with patch.dict(
            os.environ, {"CLEANER_VISION_LETTERBOX_PAD_VALUE": "gray"}, clear=True
        ):
            with self.assertRaisesRegex(RuntimeError, "integer"):
                _integer_range(
                    "CLEANER_VISION_LETTERBOX_PAD_VALUE", 114, 0, 255
                )


if __name__ == "__main__":
    unittest.main()
