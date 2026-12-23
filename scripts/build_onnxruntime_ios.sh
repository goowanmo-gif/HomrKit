#!/bin/bash
# Builds onnxruntime (official source, MIT) as an xcframework for iPhone and the Apple Silicon simulator.
# Output: Vendor/onnxruntime.xcframework (not in git).
# Why from source: the onnxruntime Swift package repo (microsoft/onnxruntime-swift-package-manager)
# was taken down in Nov 2026, and download.onnxruntime.ai currently serves a certificate that does not
# match its host name, so the prebuilt archives cannot be fetched safely.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=v1.24.2
OUT=Vendor
SRC=build/onnxruntime-src
BUILD=build/onnxruntime-ios
if [ -d "$OUT/onnxruntime.xcframework" ]; then
    echo "$OUT/onnxruntime.xcframework exists"
    exit 0
fi
command -v cmake >/dev/null || { echo "cmake is needed: brew install cmake"; exit 1; }
if [ ! -d "$SRC" ]; then
    git clone --depth 1 --branch "$VERSION" https://github.com/microsoft/onnxruntime.git "$SRC"
fi
mkdir -p "$OUT" "$BUILD"
# Some bundled dependencies (psimd and others) still declare cmake_minimum_required < 3.5,
# which CMake 4 refuses unless this policy floor is set.
export CMAKE_POLICY_VERSION_MINIMUM=3.5
cat > "$BUILD/settings.json" <<'JSON'
{
    "build_osx_archs": {
        "iphoneos": ["arm64"],
        "iphonesimulator": ["arm64"]
    },
    "build_params": {
        "base": [
            "--parallel",
            "--use_xcode",
            "--build_apple_framework",
            "--use_coreml",
            "--skip_tests",
            "--cmake_extra_defines=onnxruntime_BUILD_UNIT_TESTS=OFF"
        ],
        "iphoneos": ["--ios", "--apple_deploy_target=26.0"],
        "iphonesimulator": ["--ios", "--apple_deploy_target=26.0"]
    }
}
JSON
python3 "$SRC/tools/ci_build/github/apple/build_apple_framework.py" \
    --config Release \
    --build_dir "$PWD/$BUILD" \
    "$PWD/$BUILD/settings.json"
rm -rf "$OUT/onnxruntime.xcframework"
cp -R "$BUILD/framework_out/onnxruntime.xcframework" "$OUT/"
echo "Built $OUT/onnxruntime.xcframework"
