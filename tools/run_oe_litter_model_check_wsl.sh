#!/usr/bin/env bash
set -euo pipefail

build=/opt/cleaner-vision-builds/sanitation_litter_yolo11n_640_v3
venv=/opt/cleaner-vision-oe-venv
cd "$build"
libpath=$(cat "$venv/hbdnn_library_path.txt")
export LD_LIBRARY_PATH="$libpath${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$venv/bin/hb_compile" --model ./model.onnx --march nash-e 2>&1 | tee model_check.log
