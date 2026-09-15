import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.audit_goose_leaf_support_context import audit_manifest


def test_support_context_separates_hardscape_from_soil(tmp_path: Path) -> None:
    labels = tmp_path / "labels" / "seq"
    labels.mkdir(parents=True)
    asphalt = np.full((32, 32), 23, dtype=np.uint8)
    asphalt[12:20, 12:20] = 5
    soil = np.full((32, 32), 31, dtype=np.uint8)
    soil[12:20, 12:20] = 5
    Image.fromarray(asphalt).save(labels / "asphalt.png.png")
    Image.fromarray(soil).save(labels / "soil.png.png")
    manifest = tmp_path / "subset.json"
    manifest.write_text(json.dumps({"records": [
        {"sequence": "seq", "stem": "asphalt.png", "kind": "positive"},
        {"sequence": "seq", "stem": "soil.png", "kind": "positive"},
    ]}), encoding="utf-8")

    result = audit_manifest(manifest, tmp_path / "report.json", ring_radius_px=4)
    assert result["rows"][0]["hardscape_context_fraction"] == 1.0
    assert result["rows"][1]["hardscape_context_fraction"] == 0.0
    assert result["rows"][1]["generic_traversable_context_fraction"] == 1.0
    assert result["aggregate"]["positive_hardscape_context_at_least_0_80"] == 1
