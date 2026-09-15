from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

from PIL import Image, ImageDraw

from .backends.binary_semantic_candidate_backend import BinarySemanticCandidateBackend
from .backends.onnx_binary_semantic_backend import OnnxBinarySemanticBackend
from .pipeline import VisionPipeline
from .tracker import IouTracker
from .multimodel_runtime import surface_evidence_for_leaf_polygons


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_leaf_onnx_replay(
    image_path: str | Path,
    output_json: str | Path,
    output_overlay: str | Path,
    *,
    probability_backend: Any,
    surface_backend: Any | None = None,
    confidence: float,
    minimum_component_area_px: int,
    minimum_traversable_probability: float = 0.80,
    minimum_valid_contact_fraction: float = 0.80,
    context_ring_fraction: float = 0.10,
    context_ring_min_px: int = 6,
    context_ring_max_px: int = 48,
) -> dict[str, Any]:
    for value in (minimum_traversable_probability, minimum_valid_contact_fraction):
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("surface gate thresholds must be in [0, 1]")
    image = Path(image_path).resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    with Image.open(image) as source:
        source.load()
        width, height = source.size
        rendered = source.convert("RGBA")
    backend = BinarySemanticCandidateBackend(
        probability_backend,
        class_id=1,
        class_name="fallen_leaf_patch",
        confidence=confidence,
        minimum_component_area_px=minimum_component_area_px,
    )
    pipeline = VisionPipeline(
        backend,
        source="offline_real_image",
        frame_id="camera_front_optical_frame",
        tracker=IouTracker(starting_id=1_000_001),
        allowed_classes={1: "fallen_leaf_patch"},
    )
    capture_ns = time.monotonic_ns()
    event = pipeline.process(
        str(image), image_width=width, image_height=height,
        frame_seq=0, capture_monotonic_ns=capture_ns,
    )
    surface_gate = None
    accepted_ids = {item.track_id for item in event.detections}
    if surface_backend is not None:
        surface_probability, surface_timing = surface_backend.predict(str(image))
        evidence = surface_evidence_for_leaf_polygons(
            event, surface_probability, surface_backend.model_info,
            context_ring_fraction=context_ring_fraction,
            context_ring_min_px=context_ring_min_px,
            context_ring_max_px=context_ring_max_px,
        )
        accepted_ids = {
            item.target_id for item in evidence
            if (
                item.traversable_probability >= minimum_traversable_probability
                and item.valid_contact_fraction >= minimum_valid_contact_fraction
            )
        }
        surface_gate = {
            "schema": "cleaner.vision-leaf-surface-gate/1.0",
            "evaluated": len(event.detections),
            "accepted": len(accepted_ids),
            "rejected": len(event.detections) - len(accepted_ids),
            "minimum_traversable_probability": minimum_traversable_probability,
            "minimum_valid_contact_fraction": minimum_valid_contact_fraction,
            "sampling_method": "outside_polygon_context_ring",
            "context_ring_fraction": context_ring_fraction,
            "context_ring_min_px": context_ring_min_px,
            "context_ring_max_px": context_ring_max_px,
            "surface_model": surface_backend.model_info.name,
            "surface_model_sha256": surface_backend.model_info.sha256,
            "surface_timing_ms": surface_timing,
            "evidence": [item.__dict__ for item in evidence],
            "motion_authorized": False,
        }
    overlay_layer = Image.new("RGBA", rendered.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay_layer)
    for detection in event.detections:
        accepted = detection.track_id in accepted_ids
        outline = (0, 220, 80, 255) if accepted else (255, 40, 0, 255)
        fill = (0, 220, 80, 76) if accepted else (255, 80, 0, 76)
        if detection.polygon_xy_px:
            draw.polygon(detection.polygon_xy_px, fill=fill, outline=outline)
        draw.rectangle(detection.bbox_xyxy_px, outline=outline, width=3)
        draw.text(
            (detection.bbox_xyxy_px[0] + 3, detection.bbox_xyxy_px[1] + 3),
            f"fallen_leaf_patch {detection.score:.3f} {'MAP' if accepted else 'REJECT'}",
            fill=(255, 255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0, 255),
        )
    rendered = Image.alpha_composite(rendered, overlay_layer).convert("RGB")
    overlay = Path(output_overlay).resolve()
    overlay.parent.mkdir(parents=True, exist_ok=True)
    rendered.save(overlay, quality=92)
    report = {
        "schema": "cleaner.vision-leaf-onnx-real-image-replay/1.0",
        "input": {
            "path": str(image),
            "sha256": _sha256(image),
            "width": width,
            "height": height,
        },
        "threshold": float(confidence),
        "minimum_component_area_px": int(minimum_component_area_px),
        "detections": len(event.detections),
        "map_candidate_detections": len(accepted_ids),
        "event": event.to_dict({1: "fallen_leaf_patch"}),
        "surface_gate": surface_gate,
        "overlay": {"path": str(overlay), "sha256": _sha256(overlay)},
        "claims": {
            "real_public_image": True,
            "host_onnx_inference": True,
            "same_frame_surface_gate": surface_gate is not None,
            "target_vehicle_validation": False,
            "s100p_hbm_validation": False,
            "map_localization_validation": False,
            "motion_authorized": False,
        },
    }
    output = Path(output_json).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hash-bound host ONNX fallen-leaf polygon replay on one real image"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-overlay", required=True)
    parser.add_argument("--confidence", type=float, default=0.65)
    parser.add_argument("--minimum-component-area-px", type=int, default=400)
    parser.add_argument("--surface-model")
    parser.add_argument("--surface-expected-sha256")
    parser.add_argument("--minimum-traversable-probability", type=float, default=0.80)
    parser.add_argument("--minimum-valid-contact-fraction", type=float, default=0.80)
    parser.add_argument("--context-ring-fraction", type=float, default=0.10)
    parser.add_argument("--context-ring-min-px", type=int, default=6)
    parser.add_argument("--context-ring-max-px", type=int, default=48)
    args = parser.parse_args()
    backend = OnnxBinarySemanticBackend(
        args.model,
        expected_sha256=args.expected_sha256,
        class_names=("background", "fallen_leaf_patch"),
    )
    if bool(args.surface_model) != bool(args.surface_expected_sha256):
        raise ValueError("surface model and SHA-256 must be provided together")
    surface_backend = None
    if args.surface_model:
        surface_backend = OnnxBinarySemanticBackend(
            args.surface_model,
            expected_sha256=args.surface_expected_sha256,
            class_names=("nontraversable", "traversable"),
        )
    report = run_leaf_onnx_replay(
        args.input, args.output_json, args.output_overlay,
        probability_backend=backend,
        surface_backend=surface_backend,
        confidence=args.confidence,
        minimum_component_area_px=args.minimum_component_area_px,
        minimum_traversable_probability=args.minimum_traversable_probability,
        minimum_valid_contact_fraction=args.minimum_valid_contact_fraction,
        context_ring_fraction=args.context_ring_fraction,
        context_ring_min_px=args.context_ring_min_px,
        context_ring_max_px=args.context_ring_max_px,
    )
    print(json.dumps({
        "schema": report["schema"],
        "detections": report["detections"],
        "map_candidate_detections": report["map_candidate_detections"],
        "output": str(Path(args.output_json).resolve()),
        "motion_authorized": False,
    }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
