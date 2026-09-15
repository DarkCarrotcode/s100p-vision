#!/usr/bin/env bash
set -euo pipefail

source_archive=/mnt/h/00000shijue/toolchains/drobotics_oe_3.7.0/oe-package-3.7.0-s100-s600.tgz
destination=/opt/drobotics_s100_s600_open_explorer_v3.7.0
receipt=/mnt/h/00000shijue/wsl_oe_extract_receipt.txt
expected_sha256=de90da5cf58879a0883bb47856232514c3cc30e368d8864911bd05e267229c5b

test -f "$source_archive"
test ! -e "$receipt"

exec >"$receipt" 2>&1
echo schema=cleaner.vision-oe-wsl-extract/1.0
echo distribution=CleanerVisionOE
echo architecture="$(uname -m)"
echo python="$(python3 --version 2>&1)"
echo source_archive="$source_archive"
echo expected_sha256="$expected_sha256"
printf '%s  %s\n' "$expected_sha256" "$source_archive" | sha256sum -c -

if [[ -e "$destination" ]]; then
    echo destination_preexisted=true
else
    tar -xzf "$source_archive" -C /opt
    echo destination_preexisted=false
fi

test -d "$destination/package/host/ai_toolchain"
test -f "$destination/package/host/ai_toolchain/hbdk4_compiler-4.7.5-cp310-cp310-manylinux_2_17_x86_64.whl"
echo destination="$destination"
echo extracted_files="$(find "$destination" -type f | wc -l)"
echo extracted_size="$(du -sh "$destination" | awk '{print $1}')"
echo requirements_begin
sed -n '1,240p' "$destination/package/host/ai_toolchain/requirements.txt"
echo requirements_end
