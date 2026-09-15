from __future__ import annotations

import hashlib
import json

from PIL import Image

from tools.audit_traversable_surface import run_audit


def test_real_image_audit_writes_hash_bound_mask_overlay_and_rejection(tmp_path) -> None:
    image_path = tmp_path / "frame.jpg"
    Image.new("RGB", (100, 80), "gray").save(image_path)
    labels_path = tmp_path / "frame.txt"
    labels_path.write_text("0 0.80 0.75 0.10 0.10\n", encoding="utf-8")
    polygon_path = tmp_path / "surface.json"
    polygon_path.write_text(json.dumps({
        "schema": "sanitation-manual-surface-polygons/1",
        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
        "traversable_polygons": [[[0, 40], [50, 40], [50, 80], [0, 80]]],
    }), encoding="utf-8")
    output = tmp_path / "audit"
    report = run_audit(image_path, labels_path, polygon_path, output)
    assert report["summary"] == {"detections": 1, "passed": 0, "rejected": 1}
    assert report["detections"][0]["surface_gate"]["fraction"] == 0.0
    assert report["qualified_for_target_vehicle"] is False
    assert (output / "traversable_mask.png").is_file()
    assert (output / "surface_gate_overlay.jpg").is_file()
