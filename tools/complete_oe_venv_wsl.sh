#!/usr/bin/env bash
set -euo pipefail

partial=/opt/cleaner-vision-oe-venv.partial.v2
final=/opt/cleaner-vision-oe-venv
receipt=/mnt/h/00000shijue/wsl_oe_venv_complete_receipt.txt

test -x "$partial/bin/hb_compile"
test ! -e "$final"
test ! -e "$receipt"
exec >"$receipt" 2>&1

echo schema=cleaner.vision-oe-wsl-venv-complete/1.0
echo status=validating
"$partial/bin/python" - <<'PY'
import cv2
import hbdk4
import hmct
import numpy
import onnx
import onnxruntime
import pycocotools
import torch

assert numpy.__version__ == "1.23.0", numpy.__version__
assert onnx.__version__ == "1.15.0", onnx.__version__
assert onnxruntime.__version__ == "1.19.0", onnxruntime.__version__
assert cv2.__version__ == "4.6.0", cv2.__version__
assert not torch.cuda.is_available()
print("critical_imports=ok")
print("numpy=" + numpy.__version__)
print("onnx=" + onnx.__version__)
print("onnxruntime=" + onnxruntime.__version__)
print("opencv=" + cv2.__version__)
print("torch=" + torch.__version__)
print("torch_cuda=false")
PY

libpath=$(cat "$partial/hbdnn_library_path.txt")
LD_LIBRARY_PATH="$libpath${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$partial/bin/hb_compile" --help >/dev/null
echo hb_compile_help=ok
set +e
pip_check_output=$("$partial/bin/python" -m pip check 2>&1)
pip_check_status=$?
set -e
printf '%s\n' "$pip_check_output"
if [ "$pip_check_status" -ne 0 ] && \
   [ "$pip_check_output" != "pygobject 3.42.1 requires pycairo, which is not installed." ]; then
  echo unexpected_pip_check_failure=true
  exit "$pip_check_status"
fi
echo pip_check_known_system_warning_only=true
"$partial/bin/python" -m pip freeze | sort
mv "$partial" "$final"
echo status=ready
echo final="$final"
