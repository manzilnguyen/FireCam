"""
Edge Optimization & Benchmark Tool (ONNX & TensorRT)
Exports YOLOv8n/s to ONNX and compiles to NVIDIA TensorRT Engine.
Measures latency (ms), FPS, and model footprint for Industrial Surveillance.
Author: Nguyen Duc Manh (Lead), Nguyen Van An - Class KNU K23
"""

import os
import sys
import time
import argparse
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def export_and_benchmark(
    weights_path,
    imgsz=640,
    device=0,
    benchmark_frames=500
):
    print("=" * 75)
    print("EDGE DEPLOYMENT OPTIMIZATION: PYTORCH -> ONNX -> TENSORRT")
    print(f"Source Weights : {weights_path}")
    print(f"Resolution     : {imgsz}x{imgsz}")
    print(f"Target Device  : cuda:{device}" if device != 'cpu' else "Target Device : CPU")
    print("=" * 75)

    base_path = Path(weights_path)
    model = YOLO(weights_path)

    # 1. Benchmark PyTorch Baseline
    print("\n[1/3] Benchmarking PyTorch Baseline (.pt)...")
    dummy_input = np.random.randint(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
    
    # Warmup
    for _ in range(30):
        _ = model(dummy_input, device=device, verbose=False)

    times = []
    for _ in range(benchmark_frames):
        t0 = time.perf_counter()
        _ = model(dummy_input, device=device, verbose=False)
        times.append(time.perf_counter() - t0)

    pt_latency = np.median(times) * 1000
    pt_fps = 1000.0 / pt_latency
    pt_size_mb = os.path.getsize(weights_path) / (1024 * 1024)
    print(f" -> PyTorch Latency : {pt_latency:.2f} ms | Throughput : {pt_fps:.1f} FPS | Size: {pt_size_mb:.2f} MB")

    # 2. Export to ONNX (FP16 / Dynamic)
    print("\n[2/3] Exporting to ONNX Format (Half Precision FP16)...")
    try:
        onnx_path = model.export(
            format="onnx",
            imgsz=imgsz,
            half=True,           # FP16 half precision
            dynamic=False,       # Static shape for highest inference speed on edge
            simplify=True,       # ONNX-simplifier graph optimization
            opset=17
        )
        onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f" -> Exported ONNX to : {onnx_path} (Size: {onnx_size_mb:.2f} MB)")

        # Benchmark ONNX with Ultralytics
        onnx_model = YOLO(onnx_path, task='detect')
        for _ in range(30):
            _ = onnx_model(dummy_input, device=device, verbose=False)

        times_onnx = []
        for _ in range(benchmark_frames):
            t0 = time.perf_counter()
            _ = onnx_model(dummy_input, device=device, verbose=False)
            times_onnx.append(time.perf_counter() - t0)

        onnx_latency = np.median(times_onnx) * 1000
        onnx_fps = 1000.0 / onnx_latency
        print(f" -> ONNX FP16 Latency : {onnx_latency:.2f} ms | Throughput : {onnx_fps:.1f} FPS")
    except Exception as e:
        print(f"[!] ONNX Export/Benchmark warning: {e}")
        onnx_latency, onnx_fps, onnx_size_mb = 0, 0, 0

    # 3. Export to TensorRT Engine (FP16 Mode)
    print("\n[3/3] Exporting to NVIDIA TensorRT Engine (.engine)...")
    try:
        engine_path = model.export(
            format="engine",
            imgsz=imgsz,
            half=True,           # FP16 Tensor Cores
            device=device,
            workspace=4          # 4GB workspace for layer fusion tuning
        )
        engine_size_mb = os.path.getsize(engine_path) / (1024 * 1024)
        print(f" -> Exported TensorRT Engine to: {engine_path} (Size: {engine_size_mb:.2f} MB)")

        # Benchmark TensorRT Engine
        trt_model = YOLO(engine_path, task='detect')
        for _ in range(30):
            _ = trt_model(dummy_input, device=device, verbose=False)

        times_trt = []
        for _ in range(benchmark_frames):
            t0 = time.perf_counter()
            _ = trt_model(dummy_input, device=device, verbose=False)
            times_trt.append(time.perf_counter() - t0)

        trt_latency = np.median(times_trt) * 1000
        trt_fps = 1000.0 / trt_latency
        print(f" -> TensorRT FP16 Latency : {trt_latency:.2f} ms | Throughput : {trt_fps:.1f} FPS")
    except Exception as e:
        print(f"[!] TensorRT Export note (Requires TensorRT & GPU environment): {e}")
        trt_latency, trt_fps, engine_size_mb = 0, 0, 0

    # Print Summary Table
    print("\n" + "=" * 75)
    print("EDGE INFERENCE SPEEDUP SUMMARY TABLE:")
    print(f"{'Format':<20} | {'Latency (ms)':<15} | {'Throughput (FPS)':<18} | {'File Size (MB)':<15}")
    print("-" * 75)
    print(f"{'PyTorch FP32':<20} | {pt_latency:12.2f} ms | {pt_fps:14.1f} FPS | {pt_size_mb:12.2f} MB")
    if onnx_fps > 0:
        print(f"{'ONNX FP16':<20} | {onnx_latency:12.2f} ms | {onnx_fps:14.1f} FPS | {onnx_size_mb:12.2f} MB")
    if trt_fps > 0:
        print(f"{'TensorRT FP16':<20} | {trt_latency:12.2f} ms | {trt_fps:14.1f} FPS | {engine_size_mb:12.2f} MB")
    print("=" * 75)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Export and Benchmark YOLOv8 for Edge Devices")
    parser.add_argument("--weights", type=str, required=True, help="Path to best.pt weights")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=0)
    parser.add_argument("--frames", type=int, default=500)
    args = parser.parse_args()

    export_and_benchmark(
        weights_path=args.weights,
        imgsz=args.imgsz,
        device=args.device,
        benchmark_frames=args.frames
    )
