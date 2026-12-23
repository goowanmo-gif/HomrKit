#!/bin/bash
# Builds a small OpenCV (core + imgproc only) as an xcframework for iPhone and the Apple Silicon
# simulator. Output: Vendor/opencv2.xcframework (not in git). Runs on a Mac with Xcode.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=4.12.0
OUT=Vendor
SRC=build/opencv-src
if [ -f "$OUT/opencv2.xcframework/ios-arm64/libopencv2.a" ]; then
    echo "$OUT/opencv2.xcframework exists"
    exit 0
fi
command -v cmake >/dev/null || { echo "cmake is needed: brew install cmake"; exit 1; }
if [ ! -d "$SRC" ]; then
    git clone --depth 1 --branch "$VERSION" https://github.com/opencv/opencv.git "$SRC"
fi
mkdir -p "$OUT" build/opencv-ios
if [ -d build/opencv-ios/opencv2.xcframework ]; then SKIP_BUILD=1; else SKIP_BUILD=0; fi
# OpenCV defaults to iOS 9.0, which Xcode 27 no longer accepts. Match the app (iOS 26).
export IPHONEOS_DEPLOYMENT_TARGET=26.0
if [ "$SKIP_BUILD" = 0 ]; then
rm -rf build/opencv-ios/*
python3 "$SRC/platforms/apple/build_xcframework.py" \
    --out build/opencv-ios \
    --iphoneos_archs arm64 \
    --iphonesimulator_archs arm64 \
    --build_only_specified_archs \
    --disable-swift \
    --without calib3d --without dnn --without features2d --without flann --without gapi \
    --without highgui --without imgcodecs --without java --without js --without ml \
    --without objc --without objdetect --without photo --without python --without stitching \
    --without ts --without video --without videoio
fi
# OpenCV makes static libraries wrapped in macOS-style (deep) framework bundles. Xcode would embed
# those in the app and reject them on iOS, so repackage as a static-library xcframework with headers.
rm -rf "$OUT/opencv2.xcframework" build/opencv-ios/lib
args=()
for slice in ios-arm64 ios-arm64-simulator; do
    fw=build/opencv-ios/opencv2.xcframework/$slice/opencv2.framework
    mkdir -p build/opencv-ios/lib/$slice/include
    cp "$fw/Versions/A/opencv2" build/opencv-ios/lib/$slice/libopencv2.a
    cp -R "$fw/Versions/A/Headers" build/opencv-ios/lib/$slice/include/opencv2
    args+=(-library build/opencv-ios/lib/$slice/libopencv2.a -headers build/opencv-ios/lib/$slice/include)
done
xcodebuild -create-xcframework "${args[@]}" -output "$OUT/opencv2.xcframework"
echo "Built $OUT/opencv2.xcframework"
