#!/usr/bin/env bash
set -euo pipefail

build_root=/opt/cleaner-vision-builds/taco_rolid_balanced_clean_yolo11s_640_nashm_v1_default
partial="${build_root}.partial"
source_root=/mnt/h/00000shijue/output/evaluation/taco_rolid_balanced_clean_yolo11s_15_v1/s100p_candidate
model_src="$source_root/taco_rolid_yolo11s_detect_split_head_640x640.onnx"
export_report_src="$source_root/export_report.json"
equivalence_src="$source_root/split_head_equivalence.json"
images_src="$source_root/calibration_balanced_train_64"
calibration_manifest_src="$images_src/calibration_manifest.json"
preprocess_src=/mnt/h/00000shijue/tools/oe_yolo11_calibrate.py
venv=/opt/cleaner-vision-oe-venv

test -x "$venv/bin/python"
test -x "$venv/bin/hb_compile"
test -f "$model_src"
test -f "$export_report_src"
test -f "$equivalence_src"
test -f "$calibration_manifest_src"
test -f "$preprocess_src"
test ! -e "$partial"
test ! -e "$build_root"

mkdir -p "$partial/calibration_images"

"$venv/bin/python" - \
  "$model_src" "$export_report_src" "$equivalence_src" \
  "$calibration_manifest_src" "$images_src" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

model, export_path, equivalence_path, calibration_path, image_dir = map(Path, sys.argv[1:])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


expected_model = "46331c956c5666ab04cd757306f0baa3e623e944b4d6e4df52d6468ac17c8e3e"
expected_source = "ba7ef0e4dee4d95a3b0f261400632a76165bb074a9e8555a96beb10d4bef60ff"
export = json.loads(export_path.read_text(encoding="utf-8"))
equivalence = json.loads(equivalence_path.read_text(encoding="utf-8"))
calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
assert sha256(model) == expected_model
assert export["output_sha256"] == expected_model
assert export["source_model_sha256"] == expected_source
assert export["input_shape"] == [1, 3, 640, 640]
assert export["opset"] == 11
assert export["dynamic"] is False
assert export["simplify"] is False
assert equivalence["onnx_sha256"] == expected_model
assert equivalence["pytorch_sha256"] == expected_source
assert equivalence["input_shape"] == [1, 3, 640, 640]
assert equivalence["task"] == "detect"
assert equivalence["passed"] is True
assert equivalence["output_count_matches"] is True
assert calibration["image_count"] == 64
assert sorted(calibration["sources"]) == ["rolid", "taco"]
rows = calibration["images"]
assert len(rows) == 64
assert sum(row["source"] == "taco" for row in rows) == 32
assert sum(row["source"] == "rolid" for row in rows) == 32
expected_images = {
    Path(str(row["destination"]).replace("\\", "/")).name: row["sha256"]
    for row in rows
}
files = sorted(
    path for path in image_dir.iterdir()
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)
assert set(expected_images) == {path.name for path in files}
for row in rows:
    normalized = str(row["source_path"]).replace("\\", "/").lower()
    assert "/images/train/" in normalized
for path in files:
    assert sha256(path) == expected_images[path.name], path
print("model_export_equivalence_and_train_only_calibration_verified=true")
PY

cp "$model_src" "$partial/model.onnx"
cp "$export_report_src" "$partial/source_export_report.json"
cp "$equivalence_src" "$partial/source_split_head_equivalence.json"
cp "$calibration_manifest_src" "$partial/source_calibration_manifest.json"
cp "$preprocess_src" "$partial/oe_yolo11_calibrate.py"
find "$images_src" -maxdepth 1 -type f \
  \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) \
  -exec cp '{}' "$partial/calibration_images/" ';'
test "$(find "$partial/calibration_images" -type f | wc -l)" -eq 64

"$venv/bin/python" "$partial/oe_yolo11_calibrate.py" \
  --source-dir "$partial/calibration_images" \
  --output-dir "$partial/calibration_data_rgb_f32" \
  --report "$partial/calibration_report.json" \
  --size 640 \
  --pad-value 127

cat >"$partial/taco_rolid_yolo11s_640_config.yaml" <<'EOF'
model_parameters:
  onnx_model: './model.onnx'
  march: 'nash-m'
  working_dir: './model_output'
  output_model_file_prefix: 'taco_rolid_yolo11s_detect_640_nv12'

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
cudnn_dir="$venv/lib/python3.10/site-packages/nvidia/cudnn/lib"
cublas_dir="$venv/lib/python3.10/site-packages/nvidia/cublas/lib"
test -f "$cudnn_dir/libcudnn.so.9"
test -f "$cublas_dir/libcublas.so.12"
export LD_LIBRARY_PATH="$cudnn_dir:$cublas_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$venv/bin/hb_compile" --config ./taco_rolid_yolo11s_640_config.yaml \
  2>&1 | tee "$partial/formal_build_console.log"

hbm="$partial/model_output/taco_rolid_yolo11s_detect_640_nv12.hbm"
test -s "$hbm"
sha256sum \
  "$partial/model.onnx" \
  "$partial/source_export_report.json" \
  "$partial/source_split_head_equivalence.json" \
  "$partial/source_calibration_manifest.json" \
  "$partial/calibration_report.json" \
  "$partial/taco_rolid_yolo11s_640_config.yaml" \
  "$hbm" >"$partial/artifact_sha256.txt"
cat "$partial/artifact_sha256.txt"
mv "$partial" "$build_root"
echo "build_root=$build_root"
