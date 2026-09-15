#!/usr/bin/env bash
set -euo pipefail

venv=/opt/cleaner-vision-oe-venv.partial.v2
wheel_root=/opt/cleaner-vision-oe-wheels
receipt=/mnt/h/00000shijue/wsl_oe_hbdnn_runtime_receipt.txt

cudnn_name=nvidia_cudnn_cu12-9.5.1.17-py3-none-manylinux_2_28_x86_64.whl
cudnn_url=https://files.pythonhosted.org/packages/2a/78/4535c9c7f859a64781e43c969a3a7e84c54634e319a996d43ef32ce46f83/nvidia_cudnn_cu12-9.5.1.17-py3-none-manylinux_2_28_x86_64.whl
cudnn_sha=30ac3869f6db17d170e0e556dd6cc5eee02647abc31ca856634d5a40f82c15b2
cublas_name=nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
cublas_url=https://files.pythonhosted.org/packages/af/eb/ff4b8c503fa1f1796679dce648854d58751982426e4e4b37d6fce49d259c/nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
cublas_sha=08ed2686e9875d01b58e3cb379c6896df8e76c75e0d4a7f7dace3d7b6d9ef8eb

test -x "$venv/bin/python"
test ! -e "$receipt"
mkdir -p "$wheel_root"
exec > >(tee "$receipt") 2>&1

echo schema=cleaner.vision-oe-hbdnn-runtime/1.0
echo status=downloading
echo destination="$wheel_root"
echo total_expected_bytes=964126708

download_and_verify() {
  local name="$1"
  local url="$2"
  local expected_sha="$3"
  local final="$wheel_root/$name"
  local partial="$final.partial"
  if [ ! -e "$final" ]; then
    aria2c --continue=true --max-connection-per-server=16 --split=16 \
      --min-split-size=1M --file-allocation=none --auto-file-renaming=false \
      --allow-overwrite=false --dir="$wheel_root" --out="$name.partial" "$url"
    actual_sha=$(sha256sum "$partial" | awk '{print $1}')
    test "$actual_sha" = "$expected_sha"
    mv "$partial" "$final"
  fi
  actual_sha=$(sha256sum "$final" | awk '{print $1}')
  test "$actual_sha" = "$expected_sha"
  stat --printf='%n %s bytes\n' "$final"
  echo "$actual_sha  $final"
}

download_and_verify "$cublas_name" "$cublas_url" "$cublas_sha"
download_and_verify "$cudnn_name" "$cudnn_url" "$cudnn_sha"

"$venv/bin/python" -m pip install --no-deps \
  "$wheel_root/$cublas_name" "$wheel_root/$cudnn_name"

site=$($venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
libpath="$site/nvidia/cublas/lib:$site/nvidia/cudnn/lib"
echo "$libpath" >"$venv/hbdnn_library_path.txt"
LD_LIBRARY_PATH="$libpath${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$venv/bin/hb_compile" --help >/dev/null
echo hb_compile_help=ok
echo hbdnn_library_path="$libpath"
echo status=ready
