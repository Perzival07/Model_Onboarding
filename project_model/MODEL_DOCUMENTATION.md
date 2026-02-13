# Project Model Documentation

This folder contains all the models generated during the optimization pipeline for the YOLOv5 object detection project.

## Models Overview

| Filename | Type | Size | Description |
|----------|------|------|-------------|
| `best.pt` | PyTorch | ~14 MB | The best checkpoint from the initial training run. This is the source for all subsequent conversions. |
| `last.pt` | PyTorch | ~14 MB | The final checkpoint from the training run. |
| `best.onnx` | ONNX | ~29 MB | The raw export of the PyTorch model to ONNX format. |
| `best.onnx.data` | Binary | ~28 MB | External data file for `best.onnx` (if applicable). |
| `best_simplified.onnx` | ONNX | ~28 MB | The standard ONNX model optimized using `onnx-simplifier`. This removes redundant operations and fuses layers. |
| `best_quantized_int8.onnx` | ONNX (INT8) | ~7.4 MB | The dynamic INT8 quantized version of the model. Significantly smaller in size. |

## Optimization Pipeline Steps

1.  **Training**: The model was trained using YOLOv5, resulting in `best.pt`.
2.  **Export**: `best.pt` was exported to ONNX format using `export.py`, creating `best.onnx`.
3.  **Simplification**: `onnx-simplifier` was run on `best.onnx` to produce `best_simplified.onnx`.
4.  **Quantization**: Dynamic INT8 quantization was applied to `best_simplified.onnx` to create `best_quantized_int8.onnx`.

## Performance Benchmark

A benchmark was conducted to compare the **Baseline (Simplified FP32)** vs. **Quantized (INT8)** models.

### Metrics Summary

| Metric | Baseline (FP32) | Quantized (INT8) | Change |
|--------|-----------------|------------------|--------|
| **Model Size** | 29.3 MB | 7.8 MB | **-73.6%** |
| **Mean Latency** | ~38.14 ms | ~50.94 ms | +33.6% |
| **Throughput** | ~26.22 req/s | ~19.63 req/s | -25.1% |
| **Output Similarity** | - | > 0.9999 | Very high fidelity |

### detailed Benchmark Results

- **Size Reduction**: The quantized model is approximately **4x smaller** than the fp32 model, making it highly suitable for storage-constrained environments.
- **Inference Speed**: In this specific CPU benchmark run, the quantized model showed higher latency (slower speed) than the fp32 model.
    - *Note*: Dynamic quantization on CPU sometimes adds overhead for the quantization/dequantization operations at runtime. For pure speed improvements, static quantization or running on hardware with specific INT8 acceleration (like AVX512-VNNI) is often required. However, the size benefit is guaranteed.
- **Accuracy**: The cosine similarity of 0.9999 indicates that the quantized model's output is virtually identical to the baseline, preserving the model's accuracy.

## Usage

To use the quantized model for inference in Python with ONNX Runtime:

```python
import onnxruntime as ort
import numpy as np

# Load the model
session = ort.InferenceSession("best_quantized_int8.onnx")

# Prepare input (example shape for YOLOv5: 1x3x640x640)
input_name = session.get_inputs()[0].name
dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)

# Run inference
outputs = session.run(None, {input_name: dummy_input})
```
