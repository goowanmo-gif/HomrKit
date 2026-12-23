"""Dynamic int8 quantization of the homr encoder (53 MB -> 15 MB, same results on our tests)."""
import sys

from onnxruntime.quantization import quantize_dynamic

quantize_dynamic(sys.argv[1], sys.argv[2])
