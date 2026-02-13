"""
quantize.py - INT8 Quantization of ONNX Model
"""
import os
from onnxruntime.quantization import quantize_dynamic, QuantType

INPUT_MODEL  = "runs/train/exp/weights/best_simplified.onnx"
OUTPUT_MODEL = "runs/train/exp/weights/best_quantized_int8.onnx"

print(f"Input model  : {INPUT_MODEL}")
print(f"Input size   : {os.path.getsize(INPUT_MODEL) / 1e6:.1f} MB")
print("\nQuantizing FP32 → INT8 (dynamic quantization)...")

quantize_dynamic(
    model_input=INPUT_MODEL,
    model_output=OUTPUT_MODEL,
    weight_type=QuantType.QUInt8,
)

print(f"\nOutput model : {OUTPUT_MODEL}")
print(f"Output size  : {os.path.getsize(OUTPUT_MODEL) / 1e6:.1f} MB")
print("Done!")
