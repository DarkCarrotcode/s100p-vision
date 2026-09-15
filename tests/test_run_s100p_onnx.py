from __future__ import annotations

import numpy as np
from PIL import Image

from tools.run_s100p_onnx import preprocess


def test_preprocess_supports_fixed_rectangular_onnx_contract() -> None:
    image = Image.new("RGB", (800, 600), (10, 20, 30))
    tensor = preprocess(image, width=1024, height=384)
    assert tensor.shape == (1, 3, 384, 1024)
    assert tensor.dtype == np.float32
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0
