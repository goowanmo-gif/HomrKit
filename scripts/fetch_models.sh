#!/bin/bash
# Downloads the homr models (CC BY-SA 4.0, https://github.com/liebharc/homr) and makes the
# lite set HomrKit uses: fp16 segnet, int8 encoder, original decoder (already int8).
# Output: Models (not in git). Needs python3 for the encoder quantization.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=Models
TMP=build/models-download
BASE=https://github.com/liebharc/homr/releases/download/onnx_checkpoints
mkdir -p "$OUT" "$TMP"

get() { # zip name (without .zip)
    if [ ! -f "$TMP/$1.onnx" ]; then
        curl -sSLf -o "$TMP/$1.zip" "$BASE/$1.zip"
        unzip -o -q "$TMP/$1.zip" -d "$TMP"
        rm "$TMP/$1.zip"
    fi
}

get segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f_fp16
get encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497
get decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497
get numbers_v1
get staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6
get staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9

cp "$TMP/segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f_fp16.onnx" "$OUT/segnet_308_fp16.onnx"
cp "$TMP/decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx" "$OUT/decoder_617.onnx"
cp "$TMP/numbers_v1.onnx" "$TMP"/staff_relations_pdmx2-*.onnx "$TMP"/staff_pieces_h1-*.onnx "$OUT/"

if [ ! -f "$OUT/encoder_617_int8.onnx" ]; then
    if [ ! -d "$TMP/venv" ]; then
        python3 -m venv "$TMP/venv"
        "$TMP/venv/bin/pip" install -q onnx onnxruntime
    fi
    "$TMP/venv/bin/python" scripts/quantize_encoder.py \
        "$TMP/encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx" \
        "$OUT/encoder_617_int8.onnx"
fi
ls -la "$OUT"
