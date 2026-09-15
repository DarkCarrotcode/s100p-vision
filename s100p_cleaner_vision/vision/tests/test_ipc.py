from __future__ import annotations

import unittest

from cleaner_vision.ipc import UnixDatagramPublisher


class IpcTests(unittest.TestCase):
    def test_mcu_socket_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "MCU command socket"):
            UnixDatagramPublisher("/run/cleaner-mcu/command.sock")

    def test_payload_limit_is_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            UnixDatagramPublisher(max_payload_bytes=0)


if __name__ == "__main__":
    unittest.main()

