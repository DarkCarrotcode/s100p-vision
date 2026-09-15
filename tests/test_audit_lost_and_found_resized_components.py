import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.audit_lost_and_found_resized_components import audit, count_components


def test_count_components_uses_eight_connectivity() -> None:
    mask = np.zeros((3, 3), np.uint8)
    mask[0, 0] = mask[1, 1] = 1
    assert count_components(mask) == 1


def test_audit_records_resize_topology_change(tmp_path: Path) -> None:
    mask = np.zeros((8, 8), np.uint8)
    mask[1:3, 1:3] = 2
    mask[5:7, 5:7] = 2
    source = tmp_path / "mask.png"
    assert cv2.imwrite(str(source), mask)
    conversion = tmp_path / "conversion.json"
    conversion.write_text(json.dumps({
        "schema": "lost-and-found-yolo-conversion/1",
        "crop_xyxy": [0, 0, 8, 8],
        "output_size_wh": [1, 1],
        "splits": {"test": {"records": [{
            "source_mask": str(source),
            "source_mask_sha256": "unused-by-this-audit",
            "image": "converted.jpg",
            "instances": 2,
        }]}},
    }), encoding="utf-8")
    result = audit(conversion, "test")
    assert result["source_crop_components"] == 2
    assert result["resized_raster_components"] != 2
    assert result["differing_images"] == 1


def test_audit_rejects_record_count_drift(tmp_path: Path) -> None:
    mask = np.zeros((4, 4), np.uint8)
    mask[1, 1] = 2
    source = tmp_path / "mask.png"
    cv2.imwrite(str(source), mask)
    conversion = tmp_path / "conversion.json"
    conversion.write_text(json.dumps({
        "schema": "lost-and-found-yolo-conversion/1",
        "crop_xyxy": [0, 0, 4, 4],
        "output_size_wh": [4, 4],
        "splits": {"val": {"records": [{
            "source_mask": str(source), "source_mask_sha256": "x", "image": "x", "instances": 2
        }]}},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from conversion record"):
        audit(conversion, "val")
