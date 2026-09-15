#!/usr/bin/env bash
set -euo pipefail

root=/opt/drobotics_s100_s600_open_explorer_v3.7.0
receipt=/mnt/h/00000shijue/wsl_oe_inventory.txt
test -d "$root"
test ! -e "$receipt"
exec >"$receipt" 2>&1

echo schema=cleaner.vision-oe-wsl-inventory/1.0
echo top_level
find "$root" -maxdepth 2 -mindepth 1 -printf '%y %p\n' | sort
echo ai_toolchain_files
find "$root/package/host/ai_toolchain" -maxdepth 1 -type f -printf '%f %s\n' | sort
echo setup_candidates
find "$root" -maxdepth 4 -type f \( -iname '*install*' -o -iname '*setup*' -o -iname '*env*' \) -printf '%p\n' | sort | head -n 200
echo yolo_config_candidates
find "$root/samples" -type f \( -iname '*yolo*.yaml' -o -iname '*yolo*.yml' \) -printf '%p\n' | sort | head -n 80
echo venv_capability
python3 -m venv --help >/dev/null && echo python3_venv=yes || echo python3_venv=no
dpkg-query -W python3-venv python3.10-venv build-essential 2>/dev/null || true
