#!/usr/bin/env bash
set -euo pipefail

build_root=/opt/cleaner-vision-builds/roadwork_obstacle_yolo11n_seg_640_v1
partial="${build_root}.partial"
source_root=/mnt/h/00000shijue/output/deployment/roadwork_obstacle_765_epoch21_v2
model_src="$source_root/roadwork_obstacle_765_epoch21_candidate.onnx"
manifest_src="$source_root/manifest.json"
images_src="$source_root/ptq_calibration_train40"
preprocess_src=/mnt/h/00000shijue/tools/oe_yolo11_calibrate.py
receipt=/mnt/h/00000shijue/oe_roadwork_obstacle_hbm_prepare_receipt_v1.txt
venv=/opt/cleaner-vision-oe-venv

test -x "$venv/bin/python"
test -f "$model_src"
test -f "$manifest_src"
test -d "$images_src"
test -f "$preprocess_src"
test ! -e "$partial"
test ! -e "$build_root"
test ! -e "$receipt"

mkdir -p "$partial/calibration_images"
exec >"$receipt" 2>&1
echo schema=cleaner.vision-oe-obstacle-hbm-prepare/1.0
echo status=preparing

"$venv/bin/python" - "$model_src" "$manifest_src" "$images_src" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

model, manifest_path, image_dir = map(Path, sys.argv[1:])
def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assert manifest["schema"] == "roadwork-obstacle-s100p-candidate-manifest/1"
assert manifest["artifacts"]["floating_onnx"]["sha256"] == sha(model)
assert sha(model) == "2f99b26567994a18b5e9869187dd2bbe833396bf76258d3df47d81793ca07947"
rows = manifest["calibration"]["images"]
assert len(rows) == 40
files = sorted(image_dir.glob("*.jpg"))
assert len(files) == 40
expected = {
    str(row["path"]).replace("\\", "/").rsplit("/", 1)[-1]: row["sha256"]
    for row in rows
}
assert set(expected) == {path.name for path in files}
for path in files:
    assert sha(path) == expected[path.name], path
assert manifest["calibration"]["validation_sha_overlap"] == 0
assert manifest["target_vehicle_deployment_eligible"] is False
assert manifest["motion_authorized"] is False
print("manifest_and_calibration_verified=true")
PY

cp "$model_src" "$partial/model.onnx"
cp "$manifest_src" "$partial/source_manifest.json"
cp "$preprocess_src" "$partial/oe_yolo11_calibrate.py"
cp "$images_src"/*.jpg "$partial/calibration_images/"

"$venv/bin/python" "$partial/oe_yolo11_calibrate.py" \
  --source-dir "$partial/calibration_images" \
  --output-dir "$partial/calibration_data_rgb_f32" \
  --report "$partial/calibration_report.json" \
  --size 640

cat >"$partial/roadwork_obstacle_yolo11n_seg_640_config.yaml" <<'EOF'
model_parameters:
  onnx_model: './model.onnx'
  march: 'nash-e'
  working_dir: './model_output'
  output_model_file_prefix: 'roadwork_obstacle_yolo11n_seg_640_nv12'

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
test -x "$venv/bin/hb_compile"
source "$venv/bin/activate"
libpath=$(cat "$venv/hbdnn_library_path.txt")
export LD_LIBRARY_PATH="$libpath${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
hb_compile --config ./roadwork_obstacle_yolo11n_seg_640_config.yaml
EOF
chmod 0755 "$partial/build.sh"

sha256sum \
  "$partial/model.onnx" \
  "$partial/source_manifest.json" \
  "$partial/calibration_report.json" \
  "$partial/roadwork_obstacle_yolo11n_seg_640_config.yaml"
mv "$partial" "$build_root"
echo status=ready
echo build_root="$build_root"
