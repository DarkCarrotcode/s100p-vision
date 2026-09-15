from __future__ import annotations

import argparse
import json
import time


def fourcc_text(value: float) -> str:
    integer = int(value)
    return "".join(chr((integer >> (8 * index)) & 0xFF) for index in range(4)).rstrip("\x00")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read Windows camera capabilities via OpenCV")
    parser.add_argument("--maximum-index", type=int, default=8)
    parser.add_argument("--grab", action="store_true", help="Read one frame to prove capture")
    args = parser.parse_args()
    if args.maximum_index < 1:
        raise ValueError("maximum-index must be positive")

    import cv2

    devices = []
    for index in range(args.maximum_index):
        started = time.monotonic_ns()
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if not capture.isOpened():
                continue
            record = {
                "index": index,
                "backend": capture.getBackendName(),
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": float(capture.get(cv2.CAP_PROP_FPS)),
                "fourcc": fourcc_text(capture.get(cv2.CAP_PROP_FOURCC)),
                "capture_open_ms": (time.monotonic_ns() - started) / 1_000_000.0,
                "frame_grabbed": None,
            }
            if args.grab:
                ok, frame = capture.read()
                record["frame_grabbed"] = bool(ok and frame is not None)
                if ok and frame is not None:
                    record["frame_shape"] = list(frame.shape)
                    record["channel_mean_bgr"] = [
                        float(frame[:, :, channel].mean()) for channel in range(frame.shape[2])
                    ]
                    record["mean_absolute_bgr_channel_delta"] = float(
                        (
                            abs(frame[:, :, 0].astype("int16") - frame[:, :, 1].astype("int16")).mean()
                            + abs(frame[:, :, 1].astype("int16") - frame[:, :, 2].astype("int16")).mean()
                            + abs(frame[:, :, 0].astype("int16") - frame[:, :, 2].astype("int16")).mean()
                        ) / 3.0
                    )
            devices.append(record)
        finally:
            capture.release()
    print(json.dumps({
        "schema": "cleaner.vision-windows-uvc-probe/1.0",
        "capture_monotonic_ns": time.monotonic_ns(),
        "devices": devices,
        "persistent_mutation_performed": False,
        "warning": "OpenCV indices are host-session identifiers, not stable camera identities.",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
