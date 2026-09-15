#!/usr/bin/env bash
set -euo pipefail

build_root=/opt/cleaner-vision-builds/plitterstreet_candidate_yolo11n_960_nashm_v1_default
partial="${build_root}.partial"
profile_src=/mnt/h/00000shijue/output/deployment/plitterstreet_candidate_yolo11n_960_finetune15_v1/s100p_profile_manifest.json
model_src=/mnt/h/00000shijue/output/training/plitterstreet_candidate_yolo11n_960_finetune15_v1/weights/last.onnx
images_src=/mnt/h/00000shijue/output/deployment/plitterstreet_candidate_balanced_yolo11n_50/calibration_images
calibration_manifest_src="$images_src/calibration_manifest.json"
preprocess_src=/mnt/h/00000shijue/tools/oe_yolo11_calibrate.py
venv=/opt/cleaner-vision-oe-venv

test -x "$venv/bin/python"
test -x "$venv/bin/hb_compile"
test -f "$profile_src"
test -f "$model_src"
test -f "$calibration_manifest_src"
test -f "$preprocess_src"
test ! -e "$partial"
test ! -e "$build_root"

mkdir -p "$partial/calibration_images"
"$venv/bin/python" - "$profile_src" "$model_src" "$calibration_manifest_src" "$images_src" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

profile_path, model, manifest_path, image_dir = map(Path, sys.argv[1:])

def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

profile = json.loads(profile_path.read_text(encoding="utf-8"))
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
assert profile["schema"] == "sanitation-candidate-s100p-profile-handoff/1"
assert profile["input_shape_nchw"] == [1, 3, 960, 960]
assert profile["public_test_evaluated_for_this_candidate"] is False
assert profile["artifacts"]["onnx"]["sha256"] == sha(model)
assert sha(model) == "107cc94c4c5e9965fed9957530ea61ca724fb046d53c8e792d6764b7a8754a71"
assert profile["qualification"]["deployment_eligible"] is False
assert profile["qualification"]["motion_authorized"] is False
assert manifest["image_count"] == 40
rows = manifest["images"]
assert len(rows) == 40
expected = {
    str(row["destination"]).replace("\\", "/").rsplit("/", 1)[-1]: row["sha256"]
    for row in rows
}
files = sorted(
    path for path in image_dir.iterdir()
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
)
assert set(expected) == {path.name for path in files}
for row in rows:
    assert "/images/train/" in str(row["source_path"]).replace("\\", "/").lower()
for path in files:
    assert sha(path) == expected[path.name]
print("profile_model_train_only_calibration_verified=true")
PY

cp "$profile_src" "$partial/source_s100p_profile.json"
cp "$model_src" "$partial/model.onnx"
cp "$calibration_manifest_src" "$partial/source_calibration_manifest.json"
cp "$preprocess_src" "$partial/oe_yolo11_calibrate.py"
find "$images_src" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' \) -exec cp '{}' "$partial/calibration_images/" ';'
test "$(find "$partial/calibration_images" -type f | wc -l)" -eq 40

"$venv/bin/python" "$partial/oe_yolo11_calibrate.py" \
  --source-dir "$partial/calibration_images" \
  --output-dir "$partial/calibration_data_rgb_f32" \
  --report "$partial/calibration_report.json" \
  --size 960 \
  --pad-value 127

cat >"$partial/plitterstreet_candidate_yolo11n_960_default_config.yaml" <<'EOF'
model_parameters:
  onnx_model: './model.onnx'
  march: 'nash-m'
  working_dir: './model_output'
  output_model_file_prefix: 'plitterstreet_candidate_yolo11n_960_default_nv12'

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
  cal_data_type: 'float32'
  calibration_type: 'default'

compiler_parameters:
  optimize_level: 'O2'
EOF

cd "$partial"
export LD_LIBRARY_PATH="$(cat "$venv/hbdnn_library_path.txt")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$venv/bin/hb_compile" --config ./plitterstreet_candidate_yolo11n_960_default_config.yaml

sha256sum \
  "$partial/model.onnx" \
  "$partial/source_s100p_profile.json" \
  "$partial/source_calibration_manifest.json" \
  "$partial/calibration_report.json" \
  "$partial/plitterstreet_candidate_yolo11n_960_default_config.yaml" \
  "$partial/model_output/plitterstreet_candidate_yolo11n_960_default_nv12.hbm"
mv "$partial" "$build_root"
echo "build_root=$build_root"
