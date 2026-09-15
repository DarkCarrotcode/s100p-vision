from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from cleaner_vision.speed_trace import (
    SPEED_TRACE_REPORT_SCHEMA,
    SPEED_TRACE_SAMPLE_SCHEMA,
    load_replay_speed_trace,
)


def _row(frame_seq: int, speed: float, age_ms: float) -> dict:
    return {
        "schema": SPEED_TRACE_SAMPLE_SCHEMA,
        "frame_seq": frame_seq,
        "vehicle_speed_mps": speed,
        "sample_age_ms": age_ms,
    }


class ReplaySpeedTraceTests(unittest.TestCase):
    def _write(self, root: Path, rows: list[dict], *, suffix: str = "") -> Path:
        path = root / "speed.jsonl"
        text = "\n".join(json.dumps(row, sort_keys=True) for row in rows) + suffix
        path.write_text(text, encoding="utf-8")
        return path

    def test_valid_trace_is_hash_bound_and_rebased_to_capture_clock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = self._write(root, [_row(0, 0.2, 5.0), _row(1, -1.2, 151.0)])
            trace = load_replay_speed_trace(path)
            self.assertEqual(len(trace), 2)
            self.assertEqual(trace.bind_frame(0, 1_000_000_000), (0.2, 995_000_000))
            self.assertEqual(trace.bind_frame(1, 2_000_000_000), (-1.2, 1_849_000_000))
            report = trace.report()
            self.assertEqual(report["schema"], SPEED_TRACE_REPORT_SCHEMA)
            self.assertEqual(report["sample_schema"], SPEED_TRACE_SAMPLE_SCHEMA)
            self.assertEqual(report["mode"], "frame_aligned_offline_replay_only")
            self.assertEqual(
                report["source_sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
            )
            self.assertFalse(report["live_odometry_validated"])
            self.assertFalse(report["motion_authorized"])

    def test_trace_must_be_contiguous_from_zero(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(Path(directory), [_row(1, 0.2, 0.0)])
            with self.assertRaisesRegex(ValueError, "contiguous from zero"):
                load_replay_speed_trace(path)

    def test_unknown_fields_blank_lines_and_wrong_schema_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extra = _row(0, 0.2, 0.0)
            extra["wall_clock"] = "unsafe"
            with self.assertRaisesRegex(ValueError, "exactly"):
                load_replay_speed_trace(self._write(root, [extra]))
            with self.assertRaisesRegex(ValueError, "blank"):
                load_replay_speed_trace(self._write(root, [_row(0, 0.2, 0.0)], suffix="\n\n"))
            wrong = _row(0, 0.2, 0.0)
            wrong["schema"] = "cleaner.vision-speed-trace-sample/9.9"
            with self.assertRaisesRegex(ValueError, "unsupported schema"):
                load_replay_speed_trace(self._write(root, [wrong]))
            duplicate = root / "duplicate.jsonl"
            duplicate.write_text(
                '{"schema":"cleaner.vision-speed-trace-sample/1.0",'
                '"frame_seq":0,"frame_seq":1,"vehicle_speed_mps":0.2,'
                '"sample_age_ms":0.0}',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                load_replay_speed_trace(duplicate)

    def test_nonfinite_negative_age_and_unsupported_speed_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "vehicle speed"):
                load_replay_speed_trace(self._write(root, [_row(0, float("nan"), 0.0)]))
            with self.assertRaisesRegex(ValueError, "sample age"):
                load_replay_speed_trace(self._write(root, [_row(0, 0.2, -0.1)]))
            with self.assertRaisesRegex(ValueError, "unsupported vehicle speed"):
                load_replay_speed_trace(self._write(root, [_row(0, 5.1, 0.0)]))

    def test_missing_frame_and_impossible_rebase_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trace = load_replay_speed_trace(
                self._write(Path(directory), [_row(0, 0.2, 5.0)])
            )
            with self.assertRaisesRegex(ValueError, "no exactly aligned"):
                trace.bind_frame(1, 1_000_000_000)
            with self.assertRaisesRegex(ValueError, "predates"):
                trace.bind_frame(0, 1_000_000)


if __name__ == "__main__":
    unittest.main()
