#!/usr/bin/env python3
"""
YOLO Classifier Hardware Benchmark
====================================
Runs inference on random 640x640 data and reports latency,
throughput, and a pass/fail verdict against a 1-second budget.

Usage:
    python benchmark_yolo.py --model path/to/best.pt
    python benchmark_yolo.py --model path/to/best.pt --runs 200 --warmup 20 --device cuda
"""

import argparse
import platform
import time
import sys
import subprocess
from pathlib import Path

import numpy as np

# ── Argument parsing ────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="YOLO Classifier Hardware Benchmark")
parser.add_argument(
    "--model",
    default="y8l_clean4nr2_640/weights/best.pt",
    help="Path to best.pt (default: y8l_clean4nr2_640/weights/best.pt)",
)
parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640)")
parser.add_argument("--runs",  type=int, default=100, help="Number of timed inference runs (default: 100)")
parser.add_argument("--warmup", type=int, default=10, help="Warm-up runs before timing (default: 10)")
parser.add_argument(
    "--device",
    default=None,
    help="Device: 'cpu', 'cuda', 'cuda:0', 'mps', etc. Auto-detected if omitted.",
)
parser.add_argument("--batch", type=int, default=1, help="Batch size (default: 1)")
parser.add_argument("--target-ms", type=float, default=1000.0,
                    help="Latency budget in ms (default: 1000 → 1 second)")
args = parser.parse_args()

# ── Helpers ──────────────────────────────────────────────────────────────────
SEP  = "─" * 60
BOLD = lambda s: f"\033[1m{s}\033[0m"
GRN  = lambda s: f"\033[92m{s}\033[0m"
RED  = lambda s: f"\033[91m{s}\033[0m"
YLW  = lambda s: f"\033[93m{s}\033[0m"

def hr(): print(SEP)

def fmt_ms(ms: float) -> str:
    return f"{ms:8.2f} ms"

def pct_bar(value, target, width=30) -> str:
    ratio = min(value / target, 2.0)
    filled = int(ratio * width)
    bar = "█" * filled + "░" * (width - filled)
    colour = GRN if ratio <= 1.0 else RED
    return colour(f"[{bar}] {ratio*100:.0f}% of budget")

# ── System info ──────────────────────────────────────────────────────────────
def system_info() -> dict:
    info = {
        "OS":      platform.platform(),
        "Python":  platform.python_version(),
        "Machine": platform.machine(),
        "Processor": platform.processor() or "N/A",
    }
    # CPU core count
    try:
        import os
        info["CPU cores"] = str(os.cpu_count())
    except Exception:
        pass
    # RAM
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / 1e9
        info["RAM"] = f"{ram_gb:.1f} GB"
    except ImportError:
        info["RAM"] = "psutil not installed"
    # GPU
    try:
        import torch
        if torch.cuda.is_available():
            info["GPU"] = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            info["GPU VRAM"] = f"{mem:.1f} GB"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["GPU"] = "Apple MPS"
        else:
            info["GPU"] = "None / CPU only"
    except ImportError:
        info["GPU"] = "torch not available"
    return info

# ── YOLO inference ───────────────────────────────────────────────────────────
def run_benchmark(model_path: str, imgsz: int, runs: int, warmup: int,
                  device: str | None, batch: int, target_ms: float):

    print()
    hr()
    print(BOLD("  YOLO CLASSIFIER — HARDWARE BENCHMARK"))
    hr()

    # System info
    sysinfo = system_info()
    print(BOLD("\n  System"))
    for k, v in sysinfo.items():
        print(f"    {k:<14}: {v}")

    # Load model
    print(BOLD(f"\n  Loading model: {model_path}"))
    try:
        from ultralytics import YOLO
    except ImportError:
        print(RED("  ✗ ultralytics not installed — run: pip install ultralytics"))
        sys.exit(1)

    model_path = Path(model_path)
    if not model_path.exists():
        print(RED(f"  ✗ Model file not found: {model_path}"))
        sys.exit(1)

    model = YOLO(str(model_path))

    # Resolve device
    import torch
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    print(f"    Device         : {BOLD(device)}")
    print(f"    Image size     : {imgsz}×{imgsz}")
    print(f"    Batch size     : {batch}")
    print(f"    Warm-up runs   : {warmup}")
    print(f"    Timed runs     : {runs}")
    print(f"    Latency budget : {target_ms:.0f} ms")

    # Generate random input  (B, C, H, W) uint8 0-255
    rng = np.random.default_rng(42)
    # YOLO predict accepts numpy HWC images; we pass a list for batching
    fake_imgs = [
        rng.integers(0, 255, (imgsz, imgsz, 3), dtype=np.uint8)
        for _ in range(batch)
    ]

    # Warm-up
    print(BOLD(f"\n  Warm-up ({warmup} runs) …"))
    for _ in range(warmup):
        _ = model.predict(fake_imgs, device=device, verbose=False, imgsz=imgsz)

    # Timed runs
    print(BOLD(f"  Benchmarking ({runs} runs) …"))
    latencies = []
    for i in range(runs):
        t0 = time.perf_counter()
        _ = model.predict(fake_imgs, device=device, verbose=False, imgsz=imgsz)
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)   # → ms
        if (i + 1) % max(1, runs // 5) == 0:
            pct = (i + 1) / runs * 100
            print(f"    {pct:5.0f}%  last={latencies[-1]:.1f} ms")

    # Stats
    arr     = np.array(latencies)
    p50     = np.percentile(arr, 50)
    p90     = np.percentile(arr, 90)
    p95     = np.percentile(arr, 95)
    p99     = np.percentile(arr, 99)
    mean_ms = arr.mean()
    std_ms  = arr.std()
    min_ms  = arr.min()
    max_ms  = arr.max()
    fps     = batch * 1000 / mean_ms   # images per second

    # Results
    print()
    hr()
    print(BOLD("  RESULTS"))
    hr()
    print(f"    {'Mean latency':<18}: {fmt_ms(mean_ms)}  ±{std_ms:.2f} ms")
    print(f"    {'Min  latency':<18}: {fmt_ms(min_ms)}")
    print(f"    {'Max  latency':<18}: {fmt_ms(max_ms)}")
    print(f"    {'p50  latency':<18}: {fmt_ms(p50)}")
    print(f"    {'p90  latency':<18}: {fmt_ms(p90)}")
    print(f"    {'p95  latency':<18}: {fmt_ms(p95)}")
    print(f"    {'p99  latency':<18}: {fmt_ms(p99)}")
    print(f"    {'Throughput':<18}: {fps:.1f} img/s  (batch={batch})")

    # Budget verdict (use p95 for realistic worst-case)
    verdict_ms = p95
    print()
    print(f"    Budget check (p95 vs {target_ms:.0f} ms)")
    print(f"    {pct_bar(verdict_ms, target_ms)}")

    pass_fail = verdict_ms <= target_ms
    verdict   = GRN("  ✓  PASS — fits within 1-second budget") if pass_fail \
                else RED("  ✗  FAIL — exceeds 1-second budget")
    print()
    print(BOLD(verdict))

    if not pass_fail:
        headroom = verdict_ms / target_ms
        print(YLW(f"       p95 is {headroom:.1f}× the budget ({verdict_ms:.0f} ms vs {target_ms:.0f} ms target)"))
        print("       Consider: faster GPU, TensorRT/ONNX export, smaller model, or INT8 quant.")

    # Export hint
    print()
    print(BOLD("  Quick export commands for faster inference:"))
    print(f"    TensorRT : model.export(format='engine', imgsz={imgsz})")
    print(f"    ONNX     : model.export(format='onnx',   imgsz={imgsz})")
    print(f"    OpenVINO : model.export(format='openvino', imgsz={imgsz})")
    hr()
    print()

    return {
        "device": device,
        "mean_ms": mean_ms,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "fps": fps,
        "pass": pass_fail,
    }


if __name__ == "__main__":
    run_benchmark(
        model_path=args.model,
        imgsz=args.imgsz,
        runs=args.runs,
        warmup=args.warmup,
        device=args.device,
        batch=args.batch,
        target_ms=args.target_ms,
    )
