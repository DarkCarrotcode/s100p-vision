from __future__ import annotations

import hashlib
import math
from pathlib import Path
import time
from typing import Any

from ..protocol import ModelInfo


class S100PBinarySemanticBackend:
    """One-output binary semantic HBM adapter returning full-image probability."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        class_names: tuple[str, str],
        confidence: float = 0.5,
        detector: Any | None = None,
    ) -> None:
        path = Path(model_path).resolve()
        names = tuple(str(value).strip() for value in class_names)
        if len(names) != 2 or any(not value for value in names) or len(set(names)) != 2:
            raise ValueError("binary semantic backend requires two unique class names")
        if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
            raise ValueError("binary semantic confidence must be in (0, 1)")
        if detector is None:
            if not path.is_file():
                raise FileNotFoundError(path)
            from ..vendor_runtime.detectors import S100PHbmLeafCoverageDetector

            detector = S100PHbmLeafCoverageDetector(
                str(path), confidence=float(confidence)
            )
        if not hasattr(detector, "predict_probability"):
            raise TypeError("binary semantic detector must expose predict_probability")
        self._detector = detector
        self.class_names = names
        width, height = int(detector.input_width), int(detector.input_height)
        if width <= 0 or height <= 0:
            raise ValueError("binary semantic input dimensions must be positive")
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            version = "s100p-hbm-file"
        else:
            digest = "0" * 64
            version = "injected-test-runtime"
        self.model_info = ModelInfo(
            path.stem, version, width, height,
            "drobotics-hbm-runtime-binary-semantic", digest,
        )

    def predict(self, image: str | Path) -> tuple[Any, dict[str, float]]:
        if not isinstance(image, (str, Path)):
            raise TypeError("S100P binary semantic backend requires an image path")
        started = time.perf_counter_ns()
        probability = self._detector.predict_probability(str(image))
        elapsed = (time.perf_counter_ns() - started) / 1_000_000.0
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError("NumPy is required for semantic probability validation") from error
        values = np.asarray(probability)
        if values.ndim != 2 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError("binary semantic probability must be a finite nonempty 2D array")
        if float(values.min()) < 0.0 or float(values.max()) > 1.0:
            raise ValueError("binary semantic probability must lie in [0, 1]")
        return values, {"total": elapsed}
