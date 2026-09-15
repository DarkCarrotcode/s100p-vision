"""Independent, fail-closed vision metadata pipeline for the cleaner."""

from .protocol import (
    Detection,
    FrameDetections,
    ImageInfo,
    ModelInfo,
    Position,
    Timing,
)
from .tracker import CandidateDetection, IouTracker

__all__ = [
    "CandidateDetection",
    "Detection",
    "FrameDetections",
    "ImageInfo",
    "IouTracker",
    "ModelInfo",
    "Position",
    "Timing",
]

__version__ = "0.1.0"

