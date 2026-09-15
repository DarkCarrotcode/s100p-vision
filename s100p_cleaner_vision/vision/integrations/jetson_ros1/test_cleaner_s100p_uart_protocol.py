#!/usr/bin/env python3

import importlib.util
import math
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).with_name("cleaner_s100p_uart_bridge.py")
SPEC = importlib.util.spec_from_file_location("cleaner_s100p_uart_bridge", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ProtocolTests(unittest.TestCase):
    def test_stop_and_ping(self):
        self.assertEqual(MODULE.parse_line("S")["kind"], "S")
        self.assertEqual(MODULE.parse_line("PING,abc"), {"kind": "PING", "nonce": "abc"})

    def test_velocity_is_parsed_within_envelope(self):
        self.assertEqual(
            MODULE.parse_line("V,0.05,-0.1"),
            {"kind": "V", "vx": 0.05, "wz": -0.1},
        )

    def test_malformed_and_unsafe_values_are_rejected(self):
        bad = (
            "", "S,1", "V,0.1", "V,0.1,0,extra", "V,nan,0", "V,inf,0",
            "V,0.251,0", "V,0,0.801", "P,1,2,3", "X,1", "PING,",
        )
        for line in bad:
            with self.subTest(line=line):
                with self.assertRaises(MODULE.ProtocolError):
                    MODULE.parse_line(line)

    def test_embedded_line_breaks_are_rejected(self):
        for line in ("S\n", "S\r", "V,0,0\nS"):
            with self.assertRaises(MODULE.ProtocolError):
                MODULE.parse_line(line)


if __name__ == "__main__":
    unittest.main()

