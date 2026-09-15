#!/usr/bin/env bash
set -euo pipefail

build_root=/opt/cleaner-vision-builds/goose_leaf_mnv2_fpn_384x640_nashm_v1
partial="${build_root}.partial"
workspace=/mnt/h/00000shijue
model_src="$workspace/models/s100p/sanitation_leaf_coverage_mnv2_fpn_384x640.onnx"
verification_src="$model_src.verification.json"
training_report_src="$workspace/output/training/goose_leaf_mnv2_fpn_ptq_v1/report.json"
images_src="$workspace/models/s100p/leaf_calibration_images_expanded_v3"
calibration_manifest_src="$images_src/calibration_manifest.json"
preprocess_src="$workspace/tools/oe_semantic_calibrate.py"
venv=/opt/cleaner-vision-oe-venv

test -x "$venv/bin/python"
test -x "$venv/bin/hb_compile"
test -f "$model_src"
test -f "$verification_src"
test -f "$training_report_src"
test -f "$calibration_manifest_src"
test -f "$preprocess_src"
test ! -e "$partial"
test ! -e "$build_root"

mkdir -p "$partial/calibration_images"

"$venv/bin/python" - \
  "$model_src" "$verification_src" "$training_report_src" \
  "$calibration_manifest_src" "$images_src" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

model, verification_path, training_path, calibration_path, image_dir = map(Path, sys.argv[1:])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


expected = {
    "model": "6bd887d9afde713f2471c27d7eb3eae31913119689fc5b42a302c5640dd25d43",
    "verification": "6e65104948f63fe61f907818066ec0d5d30ba39281bcfd1f53598f7826215cc7",
    "training": "e46541cd38f260767d30494e16038327f7e68f611759b65a648cdc32084a474b",
    "calibration": "0788eccabc44ae4d58637e925f00e64e05ac24305d96958a1c1323fab75ed805",
}
assert sha256(model) == expected["model"]
assert sha256(verification_path) == expected["verification"]
assert sha256(training_path) == expected["training"]
assert sha256(calibration_path) == expected["calibration"]

verification = json.loads(verification_path.read_text(encoding="utf-8"))
training = json.loads(training_path.read_text(encoding="utf-8"))
calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
assert verification["passed"] is True
assert verification["onnx_sha256"] == expected["model"]
assert verification["input"]["shape"] == [1, 3, 384, 640]
assert verification["output"]["shape"] == [1, 2, 384, 640]
assert verification["opset"] == 11
assert verification["frozen_leaf_threshold"] == 0.7
assert verification["verification"]["threshold_disagreement_pixels"] == 0
assert training["schema"] == "goose-leaf-mnv2-fpn-experiment/1.0"
assert training["dataset"]["sequence_overlap"] == []
assert training["selected_threshold"] == 0.7
assert training["qualification"]["target_vehicle"] is False
assert calibration["image_count"] == 40

rows = calibration["images"]
assert len(rows) == 40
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
    assert "/images/train/" in str(row["source_path"]).replace("\\", "/").lower()
for path in files:
    assert sha256(path) == expected_images[path.name], path
print("model_equivalence_and_train_only_calibration_verified=true")
PY

cp "$model_src" "$partial/model.onnx"
cp "$verification_src" "$partial/source_onnx_verification.json"
cp "$training_report_src" "$partial/source_training_report.json"
cp "$calibration_manifest_src" "$partial/source_calibration_manifest.json"
cp "$preprocess_src" "$partial/oe_semantic_calibrate.py"
find "$images_src" -maxdepth 1 -type f \
  \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' -o -iname '*.bmp' -o -iname '*.webp' \) \
  -exec cp '{}' "$partial/calibration_images/" ';'
test "$(find "$partial/calibration_images" -type f | wc -l)" -eq 40

"$venv/bin/python" "$partial/oe_semantic_calibrate.py" \
  --source-dir "$partial/calibration_images" \
  --output-dir "$partial/calibration_data_rgb_f32" \
  --report "$partial/calibration_report.json" \
  --width 640 \
  --height 384

cat >"$partial/leaf_mnv2_fpn_384x640_config.yaml" <<'EOF'
model_parameters:
  onnx_model: './model.onnx'
  march: 'nash-m'
  working_dir: './model_output'
  output_model_file_prefix: 'sanitation_leaf_coverage_mnv2_fpn_384x640_nv12'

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
"$venv/bin/hb_compile" --config ./leaf_mnv2_fpn_384x640_config.yaml \
  2>&1 | tee "$partial/formal_build_console.log"

hbm="$partial/model_output/sanitation_leaf_coverage_mnv2_fpn_384x640_nv12.hbm"
test -s "$hbm"
sha256sum \
  "$partial/model.onnx" \
  "$partial/source_onnx_verification.json" \
  "$partial/source_training_report.json" \
  "$partial/source_calibration_manifest.json" \
  "$partial/calibration_report.json" \
  "$partial/leaf_mnv2_fpn_384x640_config.yaml" \
  "$hbm" >"$partial/artifact_sha256.txt"
cat "$partial/artifact_sha256.txt"
mv "$partial" "$build_root"
echo "build_root=$build_root"
