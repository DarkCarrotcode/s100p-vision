#!/usr/bin/env bash
set -euo pipefail

build_root=/opt/cleaner-vision-builds/goose_leaf_lraspp_expanded_holdout_384x640_nashm_v1
partial="${build_root}.partial"
workspace=/mnt/h/00000shijue
model_src="$workspace/models/s100p/sanitation_leaf_coverage_lraspp_expanded_holdout_384x640_oe.onnx"
rewrite_report_src="$model_src.rewrite.json"
source_verification_src="$workspace/models/s100p/sanitation_leaf_coverage_lraspp_expanded_holdout_384x640.onnx.verification.json"
training_report_src="$workspace/output/training/goose_leaf_lraspp_expanded_holdout_v3/report.json"
images_src="$workspace/models/s100p/leaf_calibration_images_expanded_v3"
calibration_manifest_src="$images_src/calibration_manifest.json"
preprocess_src="$workspace/tools/oe_semantic_calibrate.py"
venv=/opt/cleaner-vision-oe-venv

test -x "$venv/bin/python"
test -x "$venv/bin/hb_compile"
test -f "$model_src"
test -f "$rewrite_report_src"
test -f "$source_verification_src"
test -f "$training_report_src"
test -f "$calibration_manifest_src"
test -f "$preprocess_src"
test ! -e "$partial"
test ! -e "$build_root"

mkdir -p "$partial/calibration_images"

"$venv/bin/python" - \
  "$model_src" "$rewrite_report_src" "$source_verification_src" "$training_report_src" \
  "$calibration_manifest_src" "$images_src" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

model, rewrite_path, source_verification_path, training_path, calibration_path, image_dir = map(Path, sys.argv[1:])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


expected_model = "a9282818bc06a173acb881ae29a0a91b6544c772ae108d852be8a8494b5b66a5"
expected_rewrite = "c95349d43ef010970d5f46b6c7e692c1bc79a47156f4128de17bbcea66234eed"
expected_source = "f98d6a4f17bb4896fd1b117f381c87d3a5451d0c009bb44bdcfc8e80c1dad16b"
rewrite = json.loads(rewrite_path.read_text(encoding="utf-8"))
source_verification = json.loads(source_verification_path.read_text(encoding="utf-8"))
training = json.loads(training_path.read_text(encoding="utf-8"))
calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
assert sha256(model) == expected_model
assert sha256(rewrite_path) == expected_rewrite
assert rewrite["passed"] is True
assert rewrite["source_onnx_sha256"] == expected_source
assert rewrite["output_onnx_sha256"] == expected_model
assert rewrite["verification"]["maximum_abs_logit_error"] <= 1e-4
assert rewrite["verification"]["maximum_abs_leaf_probability_error"] <= 1e-4
assert rewrite["verification"]["threshold_disagreement_pixels"] == 0
assert source_verification["passed"] is True
assert source_verification["onnx_sha256"] == expected_source
assert source_verification["input"]["shape"] == [1, 3, 384, 640]
assert source_verification["output"]["shape"] == [1, 2, 384, 640]
assert source_verification["opset"] == 11
assert source_verification["frozen_leaf_threshold"] == 0.65
assert training["dataset"]["sequence_overlap"] == []
assert training["dataset"]["validation_holdout_overlap"] == []
assert calibration["image_count"] == 40
rows = calibration["images"]
assert len(rows) == 40
expected_images = {
    Path(str(row["destination"]).replace("\\", "/")).name: row["sha256"]
    for row in rows
}
files = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
assert set(expected_images) == {path.name for path in files}
for row in rows:
    assert "/images/train/" in str(row["source_path"]).replace("\\", "/").lower()
for path in files:
    assert sha256(path) == expected_images[path.name], path
print("model_equivalence_and_train_only_calibration_verified=true")
PY

cp "$model_src" "$partial/model.onnx"
cp "$rewrite_report_src" "$partial/source_openexplorer_rewrite.json"
cp "$source_verification_src" "$partial/source_onnx_verification.json"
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

cat >"$partial/leaf_lraspp_384x640_config.yaml" <<'EOF'
model_parameters:
  onnx_model: './model.onnx'
  march: 'nash-m'
  working_dir: './model_output'
  output_model_file_prefix: 'sanitation_leaf_coverage_lraspp_384x640_nv12'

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
"$venv/bin/hb_compile" --config ./leaf_lraspp_384x640_config.yaml \
  2>&1 | tee "$partial/formal_build_console.log"

hbm="$partial/model_output/sanitation_leaf_coverage_lraspp_384x640_nv12.hbm"
test -s "$hbm"
sha256sum \
  "$partial/model.onnx" \
  "$partial/source_openexplorer_rewrite.json" \
  "$partial/source_onnx_verification.json" \
  "$partial/source_training_report.json" \
  "$partial/source_calibration_manifest.json" \
  "$partial/calibration_report.json" \
  "$partial/leaf_lraspp_384x640_config.yaml" \
  "$hbm" >"$partial/artifact_sha256.txt"
cat "$partial/artifact_sha256.txt"
mv "$partial" "$build_root"
echo "build_root=$build_root"
