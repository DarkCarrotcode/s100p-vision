from __future__ import annotations

import argparse
import json
from pathlib import Path
import stat
import subprocess
import tempfile
import time

from cleaner_vision.hbn_frame_ipc import UnixHbnFrameSource


def verify(server: Path) -> dict[str, object]:
    if not server.is_file():
        raise FileNotFoundError(server)
    with tempfile.TemporaryDirectory(prefix="cleaner-hbn-ipc-") as directory:
        socket_path = Path(directory) / "frames.sock"
        process = subprocess.Popen(
            [str(server), "--socket", str(socket_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 3.0
            while not socket_path.exists() and process.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("native HBN socket did not appear")
                time.sleep(0.01)
            if not socket_path.exists():
                _stdout, stderr = process.communicate(timeout=1.0)
                raise RuntimeError(
                    "native HBN socket server exited before bind: "
                    + stderr.decode("utf-8", errors="replace")
                )
            if stat.S_IMODE(socket_path.stat().st_mode) != 0o600:
                raise RuntimeError("native HBN socket permissions are not 0600")
            frames = []
            while True:
                try:
                    source = UnixHbnFrameSource(socket_path, timeout_s=2.0)
                    source.connect()
                    break
                except ConnectionRefusedError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)
            try:
                while len(frames) < 2:
                    frames.extend(source.receive())
            finally:
                source.close()
            stdout, stderr = process.communicate(timeout=3.0)
            if process.returncode != 0:
                raise RuntimeError(
                    f"native socket server failed with {process.returncode}: "
                    f"{stderr.decode('utf-8', errors='replace')}"
                )
            if stdout:
                raise RuntimeError("native frame socket server unexpectedly wrote stdout")
            expected = [
                ("front_left", "j2100-a", 7),
                ("front", "j2100-b", 8),
            ]
            actual = [
                (item.header.role, item.header.channel_id, item.header.sequence)
                for item in frames
            ]
            if actual != expected:
                raise RuntimeError(f"native socket frames mismatch: {actual!r}")
            if socket_path.exists():
                raise RuntimeError("native socket server did not remove its own endpoint")
            return {
                "protocol": "cleaner.hbn-nv12-frame/1.0",
                "transport": "AF_UNIX/SOCK_STREAM",
                "frames": len(frames),
                "roles": [item.header.role for item in frames],
                "socket_mode": "0600",
                "native_python_socket_interop": True,
                "live_camera_accessed": False,
                "map_write_allowed": False,
                "motion_authorized": False,
            }
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify native HBN AF_UNIX frame transport")
    parser.add_argument("--server", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.server), sort_keys=True))


if __name__ == "__main__":
    main()
