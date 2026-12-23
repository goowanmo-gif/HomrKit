# HomrKit

On-device sheet music recognition for iOS: a C++ port of [homr](https://github.com/liebharc/homr) with a Swift
interface. It takes a picture of a page and returns MusicXML. Everything runs on the device.

This is the source code of the score recognizer in the Roveworks Cantabile app. It is a modified version of homr, not
an official homr project. Please don't send questions about it to the homr authors.

## Changes from homr

Ported from Python to C++ in December 2026, based on homr as of December 18, 2026. Each source file names the Python
files it was ported from. Differences from the original:

- Dynamics, articulations, ornaments, stems, beams and tuplet brackets are left out of the MusicXML.
- Title detection and the training code are not included.
- The position of each note is moved onto its notehead (`note_positions.cpp`, not part of homr).
- The encoder model is quantized to 8-bit integers (`scripts/quantize_encoder.py`).
- A C interface (`capi/homr_c.h`) and a Swift wrapper (`ScoreRecognizer.swift`) were added.

## Build for iOS

Needs a Mac with Xcode, CMake and Python 3. The package targets iOS 26 or later.

```sh
scripts/build_opencv_ios.sh        # Vendor/opencv2.xcframework
scripts/build_onnxruntime_ios.sh   # Vendor/onnxruntime.xcframework, takes 20 to 30 minutes
scripts/fetch_models.sh            # Models/, about 108 MB
```

Then add this folder to your app as a local Swift package and put the `Models` folder in the app bundle.

```swift
import HomrKit

ScoreRecognizer.configure(modelDirectory: modelsURL)
let musicXML = try ScoreRecognizer.recognize(image)   // takes seconds, call it off the main thread
```

## Build the command line tool

Needs OpenCV 4 and an [ONNX Runtime release](https://github.com/microsoft/onnxruntime/releases) for your system. The
CMake file links `libonnxruntime.so`, so it works on Linux as it is.

```sh
scripts/fetch_models.sh
cmake -B build/cli -DORT_DIR=/path/to/onnxruntime
cmake --build build/cli
build/cli/homr_cli Models page.png page.musicxml
```

## License

- The code is licensed under [AGPL-3.0](LICENSE) with the [homr app permission](LICENSE_EXCEPTION.md), the same terms
  as the `homr/` directory of homr. The copyright of the original code belongs to the homr contributors.
- The models are not in this repository. `scripts/fetch_models.sh` downloads them from homr. They are homr model
  weights by the homr contributors, https://github.com/liebharc/homr, licensed under
  [CC BY-SA 4.0](LICENSE_WEIGHTS.md). The quantized encoder is under the same license.
- OpenCV (Apache-2.0) and ONNX Runtime (MIT) are downloaded by the build scripts and keep their own licenses.

An app that uses this package must show "Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0" in its
legal notices. See [LICENSE_EXCEPTION.md](LICENSE_EXCEPTION.md) for all conditions.
