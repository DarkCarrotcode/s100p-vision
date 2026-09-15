#!/usr/bin/env bash
set -euo pipefail

source_root=/opt/cleaner-vision-builds/plitterstreet_candidate_yolo11n_640_nashm_v1
build_root=/opt/cleaner-vision-builds/plitterstreet_candidate_yolo11n_640_nashm_v2_default
partial="${build_root}.partial"
config_source=/mnt/h/00000shijue/tools/plitterstreet_candidate_yolo11n_640_default_config.yaml
venv=/opt/cleaner-vision-oe-venv

test -d "$source_root/calibration_data_rgb_f32"
test -f "$source_root/model.onnx"
test -f "$config_source"
test -x "$venv/bin/hb_compile"
test ! -e "$partial"
test ! -e "$build_root"

mkdir -p "$partial"
cp -al "$source_root/calibration_data_rgb_f32" "$partial/calibration_data_rgb_f32"
cp "$source_root/model.onnx" "$partial/model.onnx"
cp "$source_root/source_manifest_v2.json" "$partial/source_manifest_v2.json"
cp "$source_root/source_s100p_profile_v3.json" "$partial/source_s100p_profile_v3.json"
cp "$source_root/source_calibration_manifest.json" "$partial/source_calibration_manifest.json"
cp "$source_root/calibration_report.json" "$partial/calibration_report.json"
cp "$config_source" "$partial/plitterstreet_candidate_yolo11n_640_default_config.yaml"

test "$(sha256sum "$partial/model.onnx" | cut -d' ' -f1)" = \
  8e210c7205be1886f30104a8079f56ba566e68dac80bd293e193c28f824cdde1
test "$(sha256sum "$partial/source_calibration_manifest.json" | cut -d' ' -f1)" = \
  212eb1b2a75bb7ba7e227c0e3b9d7f30bb32fc7af6bef547b0f33ed2c9e2f8a3
test "$(find "$partial/calibration_data_rgb_f32" -maxdepth 1 -type f -name '*.npy' | wc -l)" -eq 40

cd "$partial"
export LD_LIBRARY_PATH="$(cat "$venv/hbdnn_library_path.txt")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$venv/bin/hb_compile" --config ./plitterstreet_candidate_yolo11n_640_default_config.yaml

sha256sum \
  "$partial/model.onnx" \
  "$partial/calibration_report.json" \
  "$partial/plitterstreet_candidate_yolo11n_640_default_config.yaml" \
  "$partial/model_output/plitterstreet_candidate_yolo11n_640_default_nv12.hbm"
mv "$partial" "$build_root"
echo "build_root=$build_root"
