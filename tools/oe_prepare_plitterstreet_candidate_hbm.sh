#!/usr/bin/env bash
set -euo pipefail

build_root=/opt/cleaner-vision-builds/plitterstreet_candidate_yolo11n_640_nashm_v1
partial="${build_root}.partial"
source_root=/mnt/h/00000shijue/output/deployment/plitterstreet_candidate_balanced_yolo11n_50
model_src=/mnt/h/00000shijue/output/training/plitterstreet_candidate_balanced_yolo11n_50/weights/epoch46.onnx
manifest_src="$source_root/manifest_v2.json"
profile_src="$source_root/s100p_profile_manifest_v3.json"
calibration_manifest_src="$source_root/calibration_images/calibration_manifest.json"
images_src="$source_root/calibration_images"
preprocess_src=/mnt/h/00000shijue/tools/oe_yolo11_calibrate.py
receipt=/mnt/h/00000shijue/oe_plitterstreet_candidate_hbm_prepare_receipt_v1.txt
venv=/opt/cleaner-vision-oe-venv

test -x "$venv/bin/python"
test -x "$venv/bin/hb_compile"
test -f "$model_src"
test -f "$manifest_src"
test -f "$profile_src"
test -f "$calibration_manifest_src"
test -f "$preprocess_src"
test ! -e "$partial"
test ! -e "$build_root"
test ! -e "$receipt"

mkdir -p "$partial/calibration_images"
exec >"$receipt" 2>&1
echo schema=cleaner.vision-oe-plitterstreet-hbm-prepare/1.0
echo status=preparing

"$venv/bin/python" - "$model_src" "$manifest_src" "$profile_src" "$calibration_manifest_src" "$images_src" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

model, handoff_path, profile_path, calibration_path, image_dir = map(Path, sys.argv[1:])

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
profile = json.loads(profile_path.read_text(encoding="utf-8"))
calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
assert handoff["schema"] == "sanitation-candidate-deployment-handoff/1"
assert profile["schema"] == "sanitation-candidate-s100p-profile-handoff/1"
assert handoff["artifacts"]["onnx"]["sha256"] == sha256(model)
assert profile["artifacts"]["onnx"]["sha256"] == sha256(model)
assert sha256(model) == "8e210c7205be1886f30104a8079f56ba566e68dac80bd293e193c28f824cdde1"
assert profile["preprocess"]["padding_rgb"] == [127, 127, 127]
assert profile["qualification"]["deployment_eligible"] is False
assert profile["qualification"]["motion_authorized"] is False
assert calibration["image_count"] == 40
rows = calibration["images"]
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
    assert sha256(path) == expected[path.name], path
print("manifest_model_train_only_calibration_verified=true")
PY

cp "$model_src" "$partial/model.onnx"
cp "$manifest_src" "$partial/source_manifest_v2.json"
cp "$profile_src" "$partial/source_s100p_profile_v3.json"
cp "$calibration_manifest_src" "$partial/source_calibration_manifest.json"
cp "$preprocess_src" "$partial/oe_yolo11_calibrate.py"
find "$images_src" -maxdepth 1 -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' \) -exec cp '{}' "$partial/calibration_images/" ';'
test "$(find "$partial/calibration_images" -type f | wc -l)" -eq 40

"$venv/bin/python" "$partial/oe_yolo11_calibrate.py" \
  --source-dir "$partial/calibration_images" \
  --output-dir "$partial/calibration_data_rgb_f32" \
  --report "$partial/calibration_report.json" \
  --size 640 \
  --pad-value 127

cat >"$partial/plitterstreet_candidate_yolo11n_640_config.yaml" <<'EOF'
model_parameters:
  onnx_model: './model.onnx'
  march: 'nash-m'
  working_dir: './model_output'
  output_model_file_prefix: 'plitterstreet_candidate_yolo11n_640_nv12'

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
export LD_LIBRARY_PATH="$(cat "$venv/hbdnn_library_path.txt")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$venv/bin/hb_compile" --config ./plitterstreet_candidate_yolo11n_640_config.yaml
EOF
chmod 0755 "$partial/build.sh"

sha256sum \
  "$partial/model.onnx" \
  "$partial/source_manifest_v2.json" \
  "$partial/source_s100p_profile_v3.json" \
  "$partial/source_calibration_manifest.json" \
  "$partial/calibration_report.json" \
  "$partial/plitterstreet_candidate_yolo11n_640_config.yaml"
mv "$partial" "$build_root"
echo status=ready
echo build_root="$build_root"
