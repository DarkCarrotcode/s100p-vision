from __future__ import annotations

from tools.report_plitterstreet_cross_domain import scaled_box_bucket


def test_scaled_box_bucket_uses_letterboxed_max_dimension() -> None:
    image = {"width": 1920, "height": 1080}
    assert scaled_box_bucket({"bbox": [0, 0, 20, 20]}, image, 640) == "lt8"
    assert scaled_box_bucket({"bbox": [0, 0, 48, 20]}, image, 640) == "16_32"
    assert scaled_box_bucket({"bbox": [0, 0, 300, 20]}, image, 640) == "ge96"
