from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Any


def _glob_devices() -> list[str]:
    dev = Path("/dev")
    # /dev/port_* is used by unrelated platform services on the S100P and is
    # not a V4L2 capture-node namespace.  Including it made the read-only
    # inventory look as if dozens of cameras were present.
    patterns = ("video*", "media*", "v4l-subdev*", "iar*", "vse*")
    return sorted(str(path) for pattern in patterns for path in dev.glob(pattern))


def _run_optional(command: list[str], *, timeout_s: float = 10.0) -> dict[str, Any]:
    executable = shutil.which(command[0])
    if executable is None:
        return {"available": False, "command": command[0]}
    try:
        completed = subprocess.run(
            [executable, *command[1:]],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "available": True,
            "path": executable,
            "returncode": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "path": executable, "error": str(exc)}


def _read_optional(path: str, *, limit: int = 65536) -> dict[str, Any]:
    """Read a small system fact without changing device state."""
    candidate = Path(path)
    if not candidate.exists():
        return {"present": False}
    try:
        return {
            "present": True,
            "value": candidate.read_text(encoding="utf-8", errors="replace")[:limit].strip(),
        }
    except OSError as exc:
        return {"present": True, "error": str(exc)}


def _directory_entries(path: str, *, limit: int = 256) -> dict[str, Any]:
    candidate = Path(path)
    if not candidate.exists():
        return {"present": False, "entries": []}
    try:
        entries = sorted(child.name for child in candidate.iterdir())
        return {
            "present": True,
            "entries": entries[:limit],
            "truncated": len(entries) > limit,
        }
    except OSError as exc:
        return {"present": True, "entries": [], "error": str(exc)}


def _matching_directory_entries(
    path: str, *, fragments: tuple[str, ...], limit: int = 256,
) -> dict[str, Any]:
    candidate = Path(path)
    if not candidate.exists():
        return {"present": False, "entries": []}
    try:
        lowered = tuple(item.lower() for item in fragments)
        entries = sorted(
            child.name for child in candidate.iterdir()
            if any(fragment in child.name.lower() for fragment in lowered)
        )
        return {
            "present": True,
            "entries": entries[:limit],
            "truncated": len(entries) > limit,
        }
    except OSError as exc:
        return {"present": True, "entries": [], "error": str(exc)}


def _matching_tree_entries(
    path: str,
    *,
    fragments: tuple[str, ...],
    limit: int = 512,
) -> dict[str, Any]:
    """List matching descendants without dereferencing or mutating sysfs/procfs."""
    candidate = Path(path)
    if not candidate.exists():
        return {"present": False, "entries": []}
    lowered = tuple(item.lower() for item in fragments)
    entries: list[str] = []
    try:
        for child in candidate.rglob("*"):
            try:
                relative = child.relative_to(candidate)
            except ValueError:
                continue
            text = str(relative).lower()
            if any(fragment in text for fragment in lowered):
                entries.append(str(relative))
                if len(entries) >= limit:
                    return {"present": True, "entries": entries, "truncated": True}
        return {"present": True, "entries": entries, "truncated": False}
    except OSError as exc:
        return {"present": True, "entries": entries, "error": str(exc)}


def _kernel_camera_log(*, limit: int = 400) -> dict[str, Any]:
    executable = shutil.which("dmesg")
    if executable is None:
        return {"available": False, "command": "dmesg", "lines": []}
    fragments = (
        "camera", "sensor", "camsys", "csi", "mipi", "vin", "vio", "isp",
        "gmsl", "serdes", "serializer", "deserializer", "max967", "max20087",
        "poc", "frame", "video",
    )
    try:
        completed = subprocess.run(
            [executable, "--color=never"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        matches = [
            line for line in completed.stdout.splitlines()
            if any(fragment in line.lower() for fragment in fragments)
        ]
        return {
            "available": True,
            "path": executable,
            "returncode": completed.returncode,
            "lines": matches[-limit:],
            "total_matching_lines": len(matches),
            "truncated": len(matches) > limit,
            "stderr": completed.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": True, "path": executable, "error": str(exc), "lines": []}


def _media_topologies(*, limit: int = 8) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for node in sorted(Path("/dev").glob("media*"))[:limit]:
        result.append({"device": str(node), "topology": _run_optional([
            "media-ctl", "--device", str(node), "--print-topology",
        ], timeout_s=3.0)})
    return result


def _video_capabilities(*, limit: int = 8) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for node in sorted(Path("/dev").glob("video*"))[:limit]:
        result.append({
            "device": str(node),
            "all": _run_optional(
                ["v4l2-ctl", "--device", str(node), "--all"], timeout_s=3.0,
            ),
            "formats": _run_optional([
                "v4l2-ctl", "--device", str(node), "--list-formats-ext",
            ], timeout_s=3.0),
        })
    return result


def _i2c_inventory(*, limit: int = 256) -> dict[str, Any]:
    base = Path("/sys/bus/i2c/devices")
    if not base.exists():
        return {"present": False, "devices": []}
    devices: list[dict[str, Any]] = []
    try:
        for child in sorted(base.iterdir())[:limit]:
            item: dict[str, Any] = {"sysfs_id": child.name}
            name = _read_optional(str(child / "name"), limit=4096)
            if name.get("present"):
                item["name"] = name.get("value")
            try:
                item["driver"] = (child / "driver").resolve(strict=True).name
            except OSError:
                item["driver"] = None
            devices.append(item)
        return {
            "present": True,
            "devices": devices,
            "truncated": len(list(base.iterdir())) > limit,
        }
    except OSError as exc:
        return {"present": True, "devices": devices, "error": str(exc)}


def _device_tree_inventory() -> dict[str, Any]:
    base = Path("/proc/device-tree")
    return {
        "present": base.exists(),
        "model": _read_optional(str(base / "model"), limit=4096),
        "compatible": _read_optional(str(base / "compatible"), limit=4096),
        "chosen_bootargs": _read_optional(str(base / "chosen" / "bootargs"), limit=16384),
        "camera_related_nodes": _matching_directory_entries(
            str(base),
            fragments=("camera", "cam", "csi", "mipi", "vin", "vio", "isp", "gmsl", "max967"),
        ),
        "camera_related_tree_entries": _matching_tree_entries(
            str(base),
            fragments=(
                "camera", "cam", "csi", "mipi", "vin", "vio", "isp", "gmsl",
                "serdes", "max967", "max20087", "poc", "vcon",
            ),
        ),
    }


def _video_sysfs_metadata() -> list[dict[str, Any]]:
    base = Path("/sys/class/video4linux")
    if not base.exists():
        return []
    result: list[dict[str, Any]] = []
    for node in sorted(base.iterdir()):
        item: dict[str, Any] = {"node": node.name}
        for field in ("name", "index"):
            fact = _read_optional(str(node / field), limit=4096)
            if fact.get("present"):
                item[field] = fact.get("value")
        try:
            item["device_path"] = str((node / "device").resolve(strict=True))
        except OSError:
            item["device_path"] = None
        result.append(item)
    return result


def _thermal_zones() -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        result.append(
            {
                "zone": zone.name,
                "type": _read_optional(str(zone / "type"), limit=4096),
                "temp_millicelsius": _read_optional(str(zone / "temp"), limit=4096),
            }
        )
    return result


def collect_probe() -> dict[str, Any]:
    binaries = (
        "hrt_model_exec",
        "hb_mapper",
        "hbdk-cc",
        "hb_perf",
        "ros2",
        "v4l2-ctl",
        "media-ctl",
        "lsusb",
        "hb_model_modifier",
        "hbm_info",
    )
    modules = (
        "cv2", "numpy", "rclpy", "hobot_dnn", "horizon_nn",
        "hobot_vio", "hbn", "hbn_camera",
    )
    video_sysfs = Path("/sys/class/video4linux")
    video_nodes = sorted(Path("/dev").glob("video*"))
    media_nodes = sorted(Path("/dev").glob("media*"))
    return {
        "schema": "cleaner.vision-hardware-probe/1.1",
        "capture_monotonic_ns": time.monotonic_ns(),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "camera": {
            "device_nodes": _glob_devices(),
            "video4linux_sysfs_present": video_sysfs.exists(),
            "video4linux_sysfs_entries": sorted(
                path.name for path in video_sysfs.iterdir()
            ) if video_sysfs.exists() else [],
            "video4linux_sysfs_metadata": _video_sysfs_metadata(),
            "v4l2_list_devices": _run_optional(["v4l2-ctl", "--list-devices"]),
            "v4l2_capabilities_by_node": _video_capabilities(),
            "v4l2_capability_query_limit": 8,
            "v4l2_capability_query_truncated": len(video_nodes) > 8,
            "media_topologies_by_node": _media_topologies(),
            "media_topology_query_limit": 8,
            "media_topology_query_truncated": len(media_nodes) > 8,
            "usb_devices": _run_optional(["lsusb"]),
            "i2c_inventory": _i2c_inventory(),
            "device_tree": _device_tree_inventory(),
            "kernel_camera_log": _kernel_camera_log(),
            "loaded_camera_kernel_modules": _matching_directory_entries(
                "/sys/module",
                fragments=(
                    "camera", "cam", "csi", "mipi", "vin", "vio", "isp",
                    "gmsl", "max967", "hobot", "horizon", "sif", "gdc", "vse",
                ),
            ),
            "vendor_usb_sample": _directory_entries(
                "/app/pydev_demo/09_usb_camera_sample"
            ),
            "vendor_camera_assets": {
                path: _directory_entries(path)
                for path in (
                    "/usr/hobot/lib/sensor",
                    "/usr/hobot/lib/deserial",
                    "/usr/hobot/lib/serializer",
                    "/app/pydev_demo/mipi_camera_sample",
                    "/app/multimedia_samples",
                )
            },
        },
        "toolchain": {
            "binaries": {name: shutil.which(name) for name in binaries},
            "python_modules": {
                name: importlib.util.find_spec(name) is not None for name in modules
            },
            "ros_humble_present": Path("/opt/ros/humble").exists(),
            "tros_present": Path("/opt/tros").exists(),
            "hobot_bin": _directory_entries("/usr/hobot/bin"),
            "opt_hobot": _directory_entries("/opt/hobot"),
            "dpkg_vision_packages": _run_optional(
                [
                    "dpkg-query",
                    "-W",
                    "-f=${Package}\t${Version}\n",
                    "*hobot*",
                    "*horizon*",
                    "*hbrt*",
                    "*dnn*",
                    "*tros*",
                    "*hbn*",
                    "*vio*",
                    "*camera*",
                ]
            ),
            "os_release": _read_optional("/etc/os-release"),
            "kernel": _run_optional(["uname", "-a"]),
            "drobotics_release_candidates": {
                path: _read_optional(path, limit=16384)
                for path in (
                    "/etc/hobot-release", "/etc/drobotics-release",
                    "/etc/version", "/userdata/version",
                )
            },
            "vendor_libraries": _matching_directory_entries(
                "/usr/lib/aarch64-linux-gnu",
                fragments=("hbrt", "dnn", "hobot", "horizon", "hbn", "vio"),
            ),
        },
        "resources": {
            "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
            "root_disk": shutil.disk_usage("/")._asdict(),
            "memory": _read_optional("/proc/meminfo"),
            "ion": {
                "sys_kernel_ion": _directory_entries("/sys/kernel/ion"),
                "debugfs_ion": _directory_entries("/sys/kernel/debug/ion"),
                "debugfs_dma_buf": _directory_entries("/sys/kernel/debug/dma_buf"),
            },
            "thermal_zones": _thermal_zones(),
        },
        "notes": [
            "This probe does not open a camera stream or change a media graph.",
            "Tool presence does not prove that a model is compatible with the installed runtime.",
        ],
        "mutation_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only camera and S100P vision toolchain probe")
    parser.add_argument("--pretty", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    payload = collect_probe()
    text = json.dumps(payload, ensure_ascii=False, indent=2 if args.pretty else None, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
