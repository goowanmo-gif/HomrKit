// swift-tools-version: 6.0
// HomrKit: on-device score recognition, a C++ port of homr (https://github.com/liebharc/homr).
// The code in this package is licensed under AGPL-3.0 with the homr app permission
// (see LICENSE and LICENSE_EXCEPTION.md). Before building: scripts/build_opencv_ios.sh and scripts/build_onnxruntime_ios.sh.
import PackageDescription

let package = Package(
    name: "HomrKit",
    platforms: [.iOS("26.0"), .macOS("15.0")],
    products: [
        .library(name: "HomrKit", targets: ["HomrKit"]),
    ],
    targets: [
        .binaryTarget(name: "opencv2", path: "Vendor/opencv2.xcframework"),
        // Built from the official onnxruntime source by scripts/build_onnxruntime_ios.sh.
        .binaryTarget(name: "onnxruntime", path: "Vendor/onnxruntime.xcframework"),
        .target(
            name: "HomrCore",
            dependencies: [
                "opencv2",
                "onnxruntime",
            ],
            path: "Sources/HomrCore",
            publicHeadersPath: "capi",
            cxxSettings: [
                .headerSearchPath("include"),
                .unsafeFlags(["-O3"]),
            ],
            linkerSettings: [
                .linkedLibrary("z"),
                .linkedLibrary("c++"),
                .linkedFramework("Accelerate"),
                .linkedFramework("CoreML"),
            ]
        ),
        .target(
            name: "HomrKit",
            dependencies: ["HomrCore"],
            path: "Sources/HomrKit"
        ),
    ],
    swiftLanguageModes: [.v5],
    cxxLanguageStandard: .cxx17
)
