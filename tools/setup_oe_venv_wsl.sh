#!/usr/bin/env bash
set -euo pipefail

oe=/opt/drobotics_s100_s600_open_explorer_v3.7.0
wheel_dir="$oe/package/host/ai_toolchain"
partial=/opt/cleaner-vision-oe-venv.partial.v2
final=/opt/cleaner-vision-oe-venv
receipt=/mnt/h/00000shijue/wsl_oe_venv_receipt_v2.txt

test -d "$wheel_dir"
test ! -e "$partial"
test ! -e "$final"
test ! -e "$receipt"
exec >"$receipt" 2>&1

echo schema=cleaner.vision-oe-wsl-venv/1.0
echo status=installing
python3 -m venv "$partial"
"$partial/bin/python" -m pip install --upgrade 'pip<25' 'setuptools>=59' 'wheel>=0.42'
"$partial/bin/python" -m pip install -r "$wheel_dir/requirements.txt"
"$partial/bin/python" -m pip install \
    "$wheel_dir/hbdk4_runtime_x86_64_unknown_linux_gnu_nash-4.7.5-py3-none-any.whl" \
    "$wheel_dir/hbdk4_march-4.7.5-cp310-abi3-manylinux_2_17_x86_64.whl" \
    "$wheel_dir/hbdk4_compiler-4.7.5-cp310-cp310-manylinux_2_17_x86_64.whl" \
    "$wheel_dir/hmct-2.6.5-cp310-cp310-linux_x86_64.whl" \
    "$wheel_dir/horizon_tc_ui-3.5.3-py3-none-linux_x86_64.whl" \
    "$wheel_dir/hbdnn-1.0.3-py3-none-any.whl" \
    "$wheel_dir/hbm_infer-3.13.6-py3-none-any.whl"

"$partial/bin/python" -c 'import hbdk4, hmct, onnx, onnxruntime, cv2, numpy; print("imports=ok")'
echo commands_begin
find "$partial/bin" -maxdepth 1 -type f -printf '%f\n' | sort | grep -E 'hbdk|hb_|hmct|compile|mapper|model' || true
echo commands_end
"$partial/bin/python" -m pip freeze | sort
mv "$partial" "$final"
echo status=ready
echo final="$final"
