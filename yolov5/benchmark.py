"""
benchmark.py — Compare baseline vs quantized ONNX model
Metrics: inference time, throughput, memory usage, output similarity
"""

import os
import time
import numpy as np
import onnxruntime as ort
import psutil

BASELINE_MODEL = "runs/train/exp/weights/best_simplified.onnx"
QUANTIZED_MODEL = "runs/train/exp/weights/best_quantized_int8.onnx"
NUM_RUNS = 50  # number of inference runs for averaging
WARMUP_RUNS = 5


def get_memory_mb():
    """Current process memory in MB."""
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def benchmark_model(model_path, dummy_input, num_runs=50, warmup=5):
    """Run inference and collect latency, throughput, memory stats."""
    mem_before = get_memory_mb()
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    mem_after_load = get_memory_mb()

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Warmup
    for _ in range(warmup):
        session.run([output_name], {input_name: dummy_input})

    # Timed runs
    latencies = []
    for _ in range(num_runs):
        start = time.perf_counter()
        outputs = session.run([output_name], {input_name: dummy_input})
        latencies.append(time.perf_counter() - start)

    mem_during = get_memory_mb()

    # latencies are in seconds, convert to ms
    latencies_ms = np.array(latencies) * 1000  

    # Throughput: inferences per second (1/mean_latency_in_seconds)
    throughput = 1.0 / np.mean(latencies)

    # Some basic checks to avoid division by zero if memory reporting is weird
    model_mem = mem_after_load - mem_before
    peak_mem = mem_during - mem_before

    return {
        "output": outputs[0],
        "mean_ms": np.mean(latencies_ms),
        "std_ms": np.std(latencies_ms),
        "min_ms": np.min(latencies_ms),
        "max_ms": np.max(latencies_ms),
        "throughput": throughput, 
        "model_memory_mb": model_mem,
        "peak_memory_mb": peak_mem,
    }


def cosine_similarity(a, b):
    a_flat = a.flatten()
    b_flat = b.flatten()
    return np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat))


if __name__ == "__main__":
    # Create dummy input matching YOLOv5 expected shape
    # Adjust shape if your model differs (batch, channels, height, width)
    dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)

    print("=" * 60)
    print("  ONNX Model Benchmark: Baseline vs INT8 Quantized")
    print("=" * 60)

    # --- Baseline ---
    if not os.path.exists(BASELINE_MODEL):
        print(f"Error: Baseline model not found at {BASELINE_MODEL}")
        exit(1)
        
    print(f"\n[1/2] Benchmarking BASELINE: {BASELINE_MODEL}")
    file_size_base = os.path.getsize(BASELINE_MODEL) / 1e6
    print(f"      File size: {file_size_base:.1f} MB")
    
    # We need to capture the outputs to compare later
    base_stats = benchmark_model(BASELINE_MODEL, dummy, NUM_RUNS, WARMUP_RUNS)

    # --- Quantized ---
    if not os.path.exists(QUANTIZED_MODEL):
        print(f"Error: Quantized model not found at {QUANTIZED_MODEL}")
        exit(1)

    print(f"\n[2/2] Benchmarking QUANTIZED: {QUANTIZED_MODEL}")
    file_size_quant = os.path.getsize(QUANTIZED_MODEL) / 1e6
    print(f"      File size: {file_size_quant:.1f} MB")
    
    quant_stats = benchmark_model(QUANTIZED_MODEL, dummy, NUM_RUNS, WARMUP_RUNS)

    # --- Output similarity ---
    # We take the output from the last run of each bench
    sim = cosine_similarity(base_stats["output"], quant_stats["output"])

    # --- Report ---
    print("\n" + "=" * 60)
    print("  RESULTS")
    print("=" * 60)

    print(f"\n{'Metric':<30} {'Baseline':>12} {'Quantized':>12} {'Change':>10}")
    print("-" * 66)

    # Size
    size_diff_pct = (file_size_quant - file_size_base) / file_size_base * 100
    print(f"{'Model size (MB)':<30} {file_size_base:>12.1f} {file_size_quant:>12.1f} {size_diff_pct:>9.1f}%")

    # Latency
    lat_diff_pct = (quant_stats['mean_ms'] - base_stats['mean_ms']) / base_stats['mean_ms'] * 100
    print(f"{'Mean latency (ms)':<30} {base_stats['mean_ms']:>12.2f} {quant_stats['mean_ms']:>12.2f} {lat_diff_pct:>9.1f}%")
    
    print(f"{'Std latency (ms)':<30} {base_stats['std_ms']:>12.2f} {quant_stats['std_ms']:>12.2f}")
    print(f"{'Min latency (ms)':<30} {base_stats['min_ms']:>12.2f} {quant_stats['min_ms']:>12.2f}")
    print(f"{'Max latency (ms)':<30} {base_stats['max_ms']:>12.2f} {quant_stats['max_ms']:>12.2f}")

    # Throughput
    thru_diff_pct = (quant_stats['throughput'] - base_stats['throughput']) / base_stats['throughput'] * 100
    print(f"{'Throughput (req/s)':<30} {base_stats['throughput']:>12.2f} {quant_stats['throughput']:>12.2f} {thru_diff_pct:>9.1f}%")

    # Memory
    # Handle potentially 0 memory change slightly gracefully for division
    base_mem = max(base_stats['model_memory_mb'], 0.001)
    mem_diff_pct = (quant_stats['model_memory_mb'] - base_stats['model_memory_mb']) / base_mem * 100
    print(f"{'Model load memory (MB)':<30} {base_stats['model_memory_mb']:>12.1f} {quant_stats['model_memory_mb']:>12.1f} {mem_diff_pct:>9.1f}%")
    
    print(f"{'Peak memory (MB)':<30} {base_stats['peak_memory_mb']:>12.1f} {quant_stats['peak_memory_mb']:>12.1f}")

    print(f"\n{'Output cosine similarity:':<30} {sim:.6f}")
    print(f"{'(1.0 = identical outputs)'}")

    print("\n" + "=" * 60)
    print("  Done! Use these results for your evaluation report.")
    print("=" * 60)
