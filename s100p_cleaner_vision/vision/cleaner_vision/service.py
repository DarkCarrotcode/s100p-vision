from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import time

from PIL import Image

from .backends.s100p_hbm_backend import S100PHbmBackend
from .backends.ultralytics_backend import UltralyticsBackend
from .ipc import UnixDatagramPublisher
from .pipeline import VisionPipeline
from .replay import iter_images
from .status import VisionStatus


class _Stop:
    requested = False

    def __call__(self, _signum, _frame) -> None:
        self.requested = True


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def _float(name: str, default: float) -> float:
    value = float(os.environ.get(name, str(default)))
    if value <= 0.0:
        raise RuntimeError(f"{name} must be positive")
    return value


def _boolean(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes"}:
        return True
    if value in {"0", "false", "no"}:
        return False
    raise RuntimeError(f"{name} must be true or false")


def _integer_range(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _load_class_table(path: str | Path) -> dict[int, str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError("class table must be a JSON object")
    rows = payload.get("model_outputs")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("class table model_outputs must be a non-empty array")
    result: dict[int, str] = {}
    for row in rows:
        if not isinstance(row, dict) or set(("class_id", "class_name")) - set(row):
            raise RuntimeError("each model output needs class_id and class_name")
        class_id = row["class_id"]
        class_name = row["class_name"]
        if (
            not isinstance(class_id, int)
            or isinstance(class_id, bool)
            or class_id < 0
            or not isinstance(class_name, str)
            or not class_name.strip()
        ):
            raise RuntimeError("invalid class_id or class_name in class table")
        if class_id in result or class_name.strip() in result.values():
            raise RuntimeError("class table IDs and names must be unique")
        result[class_id] = class_name.strip()
    if sorted(result) != list(range(len(result))):
        raise RuntimeError("class table IDs must be contiguous from zero")
    return result


def _build_backend(
    backend_name: str,
    *,
    model_path: str,
    confidence: float,
    image_size: int,
):
    if backend_name == "ultralytics-pc-development":
        backend = UltralyticsBackend(
            model_path,
            confidence=confidence,
            image_size=image_size,
        )
        class_table = {
            int(key): str(value) for key, value in backend._model.names.items()
        }
        return backend, class_table
    if backend_name == "s100p-hbm":
        class_table = _load_class_table(_required("CLEANER_VISION_CLASS_TABLE"))
        backend = S100PHbmBackend(
            model_path,
            class_names=tuple(class_table[index] for index in range(len(class_table))),
            confidence=confidence,
            nms_iou=float(os.environ.get("CLEANER_VISION_NMS_IOU", "0.55")),
            segmentation=_boolean("CLEANER_VISION_HBM_SEGMENTATION", False),
            letterbox_pad_value=_integer_range(
                "CLEANER_VISION_LETTERBOX_PAD_VALUE", 114, 0, 255
            ),
        )
        return backend, class_table
    raise RuntimeError(
        "CLEANER_VISION_BACKEND must be ultralytics-pc-development or s100p-hbm"
    )


def _write_status(path: Path, status: VisionStatus) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(status.to_json() + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    backend_name = os.environ.get("CLEANER_VISION_BACKEND", "").strip()
    model_path = _required("CLEANER_VISION_MODEL")
    input_path = Path(_required("CLEANER_VISION_INPUT")).resolve()
    socket_path = os.environ.get(
        "CLEANER_VISION_DETECTIONS_SOCKET",
        "/run/cleaner-vision/detections.sock",
    )
    status_path = Path(os.environ.get(
        "CLEANER_VISION_STATUS_PATH",
        "/var/lib/cleaner-vision/status.json",
    ))
    confidence = float(os.environ.get("CLEANER_VISION_CONFIDENCE", "0.25"))
    image_size = int(os.environ.get("CLEANER_VISION_IMAGE_SIZE", "640"))
    input_fps = _float("CLEANER_VISION_INPUT_FPS", 10.0)
    images = iter_images(input_path)
    if not images:
        raise RuntimeError("CLEANER_VISION_INPUT contains no images")

    backend, class_table = _build_backend(
        backend_name,
        model_path=model_path,
        confidence=confidence,
        image_size=image_size,
    )
    pipeline = VisionPipeline(backend, allowed_classes=class_table)
    publisher = UnixDatagramPublisher(socket_path)
    stop = _Stop()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    status_path.parent.mkdir(parents=True, exist_ok=True)

    frame_seq = dropped = published = 0
    started_ns = time.monotonic_ns()
    last_capture_ns: int | None = None
    period_ns = int(1_000_000_000 / input_fps)
    while not stop.requested:
        deadline_ns = started_ns + frame_seq * period_ns
        now_ns = time.monotonic_ns()
        if now_ns < deadline_ns:
            time.sleep((deadline_ns - now_ns) / 1_000_000_000)
        capture_ns = time.monotonic_ns()
        path = images[frame_seq % len(images)]
        with Image.open(path) as image:
            width, height = image.size
        event = pipeline.process(
            str(path),
            image_width=width,
            image_height=height,
            frame_seq=frame_seq,
            capture_monotonic_ns=capture_ns,
        )
        error = None
        try:
            publisher.publish(event, class_table)
            published += 1
        except OSError as exc:
            # A missing subscriber must not create an unbounded queue. The
            # latest event is dropped and health makes the failure explicit.
            dropped += 1
            error = f"vision metadata publish failed: {exc}"
        last_capture_ns = capture_ns
        elapsed_s = max(1e-9, (time.monotonic_ns() - started_ns) / 1_000_000_000)
        status = VisionStatus(
            ready=error is None,
            camera_ready=True,
            model_ready=True,
            model=backend.model_info.name,
            input_fps=frame_seq / elapsed_s if frame_seq else 0.0,
            inference_fps=published / elapsed_s,
            dropped_frames=dropped,
            last_frame_age_ms=(time.monotonic_ns() - last_capture_ns) / 1_000_000.0,
            error=error,
            capture_monotonic_ns=time.monotonic_ns(),
        )
        _write_status(status_path, status)
        frame_seq += 1

    final = {
        "schema": "cleaner.vision-service-exit/1.0",
        "frames": frame_seq,
        "published": published,
        "dropped": dropped,
        "reason": "signal",
    }
    print(json.dumps(final, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
