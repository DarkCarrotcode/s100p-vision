from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

from cleaner_vision.hbn_frame_ipc import HbnFrameDecoder


def verify(producer: Path) -> dict[str, object]:
    if not producer.is_file():
        raise FileNotFoundError(producer)
    completed = subprocess.run(
        [str(producer)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=5.0,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"native producer failed with {completed.returncode}: "
            f"{completed.stderr.decode('utf-8', errors='replace')}"
        )
    decoder = HbnFrameDecoder()
    frames = decoder.feed(completed.stdout)
    decoder.finish()
    if len(frames) != 2:
        raise RuntimeError(f"expected two frames, received {len(frames)}")
    expected = (
        ("front_left", "j2100-a", 7, 123456789),
        ("front", "j2100-b", 8, 123456999),
    )
    for frame, wanted in zip(frames, expected, strict=True):
        actual = (
            frame.header.role,
            frame.header.channel_id,
            frame.header.sequence,
            frame.header.capture_monotonic_ns,
        )
        if actual != wanted:
            raise RuntimeError(f"native/Python frame mismatch: {actual!r} != {wanted!r}")
        if frame.header.hardware_synchronized:
            raise RuntimeError("synthetic producer must not claim hardware synchronization")
        packet = frame.to_bgr_packet()
        if tuple(packet.frame.shape) != (2, 4, 3):
            raise RuntimeError("native NV12 payload did not decode to the expected BGR shape")
    return {
        "protocol": "cleaner.hbn-nv12-frame/1.0",
        "producer": str(producer.resolve()),
        "frames": len(frames),
        "roles": [frame.header.role for frame in frames],
        "native_python_interop": True,
        "live_camera_accessed": False,
        "hardware_synchronized": False,
        "map_write_allowed": False,
        "motion_authorized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify native C to Python HBN frame IPC")
    parser.add_argument("--producer", type=Path, required=True)
    args = parser.parse_args()
    import json

    print(json.dumps(verify(args.producer), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
