#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 OUTPUT_BINARY" >&2
}

if [[ $# -ne 1 ]]; then
    usage
    exit 2
fi

readonly SAMPLE_ROOT=/app/multimedia_samples
readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly VISION_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
readonly PROFILE="${VISION_ROOT}/vendor/drobotics/imx623_lce_fov100_1920x1536_raw12_30.c"
readonly PATCH="${VISION_ROOT}/vendor/drobotics/vp_sensors_imx623_lce.patch"
readonly PRESTART_PATCH="${VISION_ROOT}/vendor/drobotics/get_vin_data_prestart_probe.patch"
readonly OUTPUT="$1"

for required in \
    "${SAMPLE_ROOT}/Makefile.in" \
    "${SAMPLE_ROOT}/utils" \
    "${SAMPLE_ROOT}/vp_sensors" \
    "${SAMPLE_ROOT}/sample_vin/get_vin_data" \
    "${PROFILE}" \
    "${PATCH}" \
    "${PRESTART_PATCH}"; do
    if [[ ! -e "${required}" ]]; then
        echo "Required input is missing: ${required}" >&2
        exit 1
    fi
done

build_root="$(mktemp -d /tmp/cleaner-imx623-build.XXXXXX)"
cleanup() {
    rm -rf -- "${build_root}"
}
trap cleanup EXIT

mkdir -p \
    "${build_root}/utils" \
    "${build_root}/vp_sensors/imx623_lce" \
    "${build_root}/sample_vin/get_vin_data"
cp -a "${SAMPLE_ROOT}/Makefile.in" "${build_root}/Makefile.in"
cp -a "${SAMPLE_ROOT}/utils/." "${build_root}/utils/"
cp -a "${SAMPLE_ROOT}/vp_sensors/." "${build_root}/vp_sensors/"
cp -a "${SAMPLE_ROOT}/sample_vin/get_vin_data/." \
    "${build_root}/sample_vin/get_vin_data/"

# Remove only copied/generated build outputs under the validated temporary root.
find "${build_root}" -type f \( -name '*.o' -o -name 'get_vin_data' \) -delete
cp -a "${PROFILE}" \
    "${build_root}/vp_sensors/imx623_lce/imx623_lce_fov100_1920x1536_raw12_30.c"

# Host copies may have timestamps later than the board clock. Normalize only the
# temporary build tree so make dependency ordering stays deterministic.
find "${build_root}" -type f -exec touch {} +

patch --batch --forward -d "${build_root}" -p1 < "${PATCH}"
patch --batch --forward -d "${build_root}" -p1 < "${PRESTART_PATCH}"
make -C "${build_root}/sample_vin/get_vin_data"

mkdir -p "$(dirname -- "${OUTPUT}")"
install -m 0755 \
    "${build_root}/sample_vin/get_vin_data/get_vin_data" \
    "${OUTPUT}"
sha256sum "${OUTPUT}"
