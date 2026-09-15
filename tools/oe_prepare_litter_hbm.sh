#!/usr/bin/env bash
set -euo pipefail

build_root=/opt/cleaner-vision-builds/sanitation_litter_yolo11n_640_v3
partial="${build_root}.partial"
model_src=/mnt/h/00000shijue/models/s100p/sanitation_litter_yolo11n.onnx
manifest_src=/mnt/h/00000shijue/data/taco_rolid_joint/train.txt
preprocess_src=/mnt/h/00000shijue/tools/oe_yolo11_calibrate.py
receipt=/mnt/h/00000shijue/oe_litter_hbm_prepare_receipt_v3.txt
venv=/opt/cleaner-vision-oe-venv

if [ ! -x "$venv/bin/python" ]; then
  venv=/opt/cleaner-vision-oe-venv.partial.v2
fi
test -x "$venv/bin/python"
test -f "$model_src"
test -f "$manifest_src"
test -f "$preprocess_src"
test ! -e "$partial"
test ! -e "$build_root"
test ! -e "$receipt"

mkdir -p "$partial/calibration_images"
exec >"$receipt" 2>&1
echo schema=cleaner.vision-oe-hbm-prepare/1.0
echo status=preparing

cp "$model_src" "$partial/model.onnx"
cp "$manifest_src" "$partial/source_train_manifest.txt"
cp "$preprocess_src" "$partial/oe_yolo11_calibrate.py"

# Keep first occurrence of each path. The joint manifest was already generated
# with deterministic seed 42 and alternates between the two source domains.
tr -d '\r' <"$manifest_src" | \
  awk '!seen[$0]++ {n++; if (n <= 64) print}' \
  >"$partial/calibration_selection_windows.txt"
sed 's#^H:/#/mnt/h/#' "$partial/calibration_selection_windows.txt" \
  >"$partial/calibration_selection_wsl.txt"

index=0
while IFS= read -r image_path; do
  test -f "$image_path"
  extension="${image_path##*.}"
  cp "$image_path" "$partial/calibration_images/$(printf '%03d' "$index").${extension}"
  index=$((index + 1))
done <"$partial/calibration_selection_wsl.txt"
test "$index" -eq 64

"$venv/bin/python" "$partial/oe_yolo11_calibrate.py" \
  --source-dir "$partial/calibration_images" \
  --output-dir "$partial/calibration_data_rgb_f32" \
  --report "$partial/calibration_report.json" \
  --size 640

cat >"$partial/sanitation_litter_yolo11n_640_config.yaml" <<'EOF'
model_parameters:
  onnx_model: './model.onnx'
  march: 'nash-e'
  working_dir: './model_output'
  output_model_file_prefix: 'sanitation_litter_yolo11n_640_nv12'

input_parameters:
  input_name: ''
  input_type_rt: 'nv12'
  input_type_train: 'rgb'
  input_layout_train: 'NCHW'
  input_shape: ''
  norm_type: 'data_scale'
  mean_value: ''
  scale_value: 0.003921568627451

calibration_parameters:
  cal_data_dir: './calibration_data_rgb_f32'
  calibration_type: 'kl'

compiler_parameters:
  optimize_level: 'O2'
EOF

cat >"$partial/build.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
venv=/opt/cleaner-vision-oe-venv
if [ ! -x "$venv/bin/hb_compile" ]; then
  venv=/opt/cleaner-vision-oe-venv.partial.v2
fi
test -x "$venv/bin/hb_compile"
source "$venv/bin/activate"
libpath=$(cat "$venv/hbdnn_library_path.txt")
export LD_LIBRARY_PATH="$libpath${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
hb_compile --config ./sanitation_litter_yolo11n_640_config.yaml
EOF
chmod 0755 "$partial/build.sh"

sha256sum \
  "$partial/model.onnx" \
  "$partial/calibration_selection_windows.txt" \
  "$partial/calibration_report.json" \
  "$partial/sanitation_litter_yolo11n_640_config.yaml"
mv "$partial" "$build_root"
echo status=ready
echo build_root="$build_root"
