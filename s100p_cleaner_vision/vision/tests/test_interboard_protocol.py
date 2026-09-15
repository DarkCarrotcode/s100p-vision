from __future__ import annotations

import json
import struct
import unittest

from cleaner_vision.interboard_bridge import BridgeProcessor, validate_app_request
from cleaner_vision.interboard_protocol import (
    InterboardDecoder, encode_message, make_message,
)


class FakeClient:
    def __init__(self):
        self.calls = []

    def call(self, request):
        self.calls.append(request)
        return {"status_code": 200, "body": {"status": "ok"}}


def request_message(request_id="r-1"):
    return make_message(
        sender="jetson", kind="app.request", sequence=7,
        request_id=request_id,
        payload={"method": "GET", "path": "/v1/health", "body": None},
        sent_at_ms=123,
    )


class InterboardProtocolTests(unittest.TestCase):
    def test_chunked_round_trip_and_noise_resynchronization(self):
        wire = b"noise" + encode_message(request_message())
        decoder = InterboardDecoder()
        output = []
        for offset in range(0, len(wire), 3):
            output.extend(decoder.feed(wire[offset:offset + 3]))
        decoder.finish()
        self.assertEqual(output, [request_message()])
        self.assertEqual(decoder.discarded_bytes, 5)

    def test_crc_corruption_is_discarded_without_executing_json(self):
        record = bytearray(encode_message(request_message()))
        record[-1] ^= 1
        decoder = InterboardDecoder()
        self.assertEqual(decoder.feed(bytes(record)), [])
        self.assertGreater(decoder.discarded_bytes, 0)

    def test_strict_schema_and_route_allowlist(self):
        with self.assertRaisesRegex(ValueError, "not allowed"):
            validate_app_request({"method": "POST", "path": "/admin", "body": {}})
        with self.assertRaisesRegex(ValueError, "only"):
            validate_app_request({
                "method": "GET", "path": "/v1/health", "body": None, "extra": True,
            })
        with self.assertRaises(ValueError):
            make_message(
                sender="jetson", kind="gpio.pulse", sequence=1,
                request_id="x", payload={}, sent_at_ms=1,
            )

    def test_request_id_deduplicates_api_side_effect(self):
        client = FakeClient()
        processor = BridgeProcessor(client)
        first = processor.process_app_request(request_message())
        second = processor.process_app_request(request_message())
        self.assertEqual(first, second)
        self.assertEqual(len(client.calls), 1)

    def test_execute_flags_are_left_for_existing_cleaner_ai_policy(self):
        request = {
            "method": "POST", "path": "/v1/command",
            "body": {"execute": True, "confirmed": False, "plan": {}},
        }
        self.assertEqual(validate_app_request(request), request)


if __name__ == "__main__":
    unittest.main()
