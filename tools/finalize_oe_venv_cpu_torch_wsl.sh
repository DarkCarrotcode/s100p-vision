#!/usr/bin/env bash
set -euo pipefail

oe=/opt/drobotics_s100_s600_open_explorer_v3.7.0
wheel_dir="$oe/package/host/ai_toolchain"
partial=/opt/cleaner-vision-oe-venv.partial.v2
final=/opt/cleaner-vision-oe-venv
receipt=/mnt/h/00000shijue/wsl_oe_venv_finalize_receipt.txt

test -x "$partial/bin/python"
test ! -e "$final"
test ! -e "$receipt"
python3 -c 'import torch; assert torch.__version__; print(torch.__version__)'

exec >"$receipt" 2>&1
echo schema=cleaner.vision-oe-wsl-venv-finalize/1.0
echo status=finalizing
echo torch_policy=Ubuntu_22.04_CPU_only_system_package

# HMCT declares unversioned torch. Expose only the distro CPU build to this
# otherwise isolated environment, rather than resolving current CUDA wheels.
sed -i 's/^include-system-site-packages = false$/include-system-site-packages = true/' \
  "$partial/pyvenv.cfg"
"$partial/bin/python" -c 'import torch, numpy; print("torch", torch.__version__, "cuda", torch.cuda.is_available()); print("numpy", numpy.__version__)'

PIP_DEFAULT_TIMEOUT=600 "$partial/bin/python" -m pip install \
  'grpcio==1.66.1' \
  'paramiko>=3.1.0' \
  'scp>=0.12.0' \
  'typeguard>=2.13.3' \
  pydot tqdm msgpack-numpy multiprocess 'schema>=0.7.2,!=0.7.3,!=0.7.6'

"$partial/bin/python" -m pip install --no-deps \
    "$wheel_dir/hbdk4_runtime_x86_64_unknown_linux_gnu_nash-4.7.5-py3-none-any.whl" \
    "$wheel_dir/hbdk4_march-4.7.5-cp310-abi3-manylinux_2_17_x86_64.whl" \
    "$wheel_dir/hbdk4_compiler-4.7.5-cp310-cp310-manylinux_2_17_x86_64.whl" \
    "$wheel_dir/hmct-2.6.5-cp310-cp310-linux_x86_64.whl" \
    "$wheel_dir/horizon_tc_ui-3.5.3-py3-none-linux_x86_64.whl" \
    "$wheel_dir/hbdnn-1.0.3-py3-none-any.whl" \
    "$wheel_dir/hbm_infer-3.13.6-py3-none-any.whl"

"$partial/bin/python" -c 'import hbdk4, hmct, onnx, onnxruntime, cv2, numpy, pycocotools, torch; print("imports=ok"); print("torch_cuda", torch.cuda.is_available())'
echo commands_begin
find "$partial/bin" -maxdepth 1 -type f -printf '%f\n' | sort | grep -E 'hbdk|hb_|hmct|compile|mapper|model' || true
echo commands_end
"$partial/bin/python" -m pip check
"$partial/bin/python" -m pip freeze | sort
mv "$partial" "$final"
echo status=ready
echo final="$final"
