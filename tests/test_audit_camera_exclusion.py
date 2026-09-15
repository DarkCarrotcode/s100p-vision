from __future__ import annotations

import json

import pytest

from sanitation_vision.geometry import CameraModel
from tools.audit_camera_exclusion import classify_contact_points, load_exclusion


def test_classify_contact_points() -> None:
    camera = CameraModel(
        100, 100, 50.0, 50.0, 50.0, 50.0, 1.0, 20.0,
        excluded_image_polygons=(((0.0, 70.0), (100.0, 70.0), (100.0, 100.0), (0.0, 100.0)),),
    )
    assert classify_contact_points(camera, [(10.0, 20.0), (20.0, 20.0)]) == "unexcluded"
    assert classify_contact_points(camera, [(10.0, 80.0), (20.0, 90.0)]) == "fully_excluded"
    assert classify_contact_points(camera, [(10.0, 20.0), (20.0, 90.0)]) == "partially_excluded"
    with pytest.raises(ValueError, match="at least one"):
        classify_contact_points(camera, [])


def test_load_exclusion_validates_schema_and_polygon(tmp_path) -> None:
    path = tmp_path / "mask.json"
    path.write_text(json.dumps({
        "schema": "sanitation-fixed-camera-exclusion/1",
        "scope": "test",
        "image_width": 100,
        "image_height": 80,
        "excluded_image_polygons": [[[0, 60], [100, 60], [100, 80], [0, 80]]],
    }), encoding="utf-8")
    width, height, polygons, payload = load_exclusion(path)
    assert (width, height) == (100, 80)
    assert payload["scope"] == "test"
    assert polygons[0][0] == (0.0, 60.0)

    path.write_text(json.dumps({
        "schema": "sanitation-fixed-camera-exclusion/1", "scope": "test",
        "image_width": 100, "image_height": 80,
        "excluded_image_polygons": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="at least one"):
        load_exclusion(path)
