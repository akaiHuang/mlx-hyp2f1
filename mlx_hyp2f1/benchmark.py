"""
Benchmark mlx-hyp2f1 against scipy.special.hyp2f1.

Usage:
    python -m mlx_hyp2f1.benchmark
"""

import time
import numpy as np
import mlx.core as mx

from mlx_hyp2f1 import hyp2f1, hyp1f1, hyp0f1


def benchmark_hyp2f1():
    """Benchmark 2F1 for various array sizes."""
    try:
        from scipy.special import hyp2f1 as scipy_hyp2f1
        has_scipy = True
    except ImportError:
        has_scipy = False
        print("scipy not found -- skipping scipy comparison\n")

    print("=" * 70)
    print("Benchmark: 2F1(0.5, 1.0, 1.5, z)")
    print("=" * 70)

    sizes = [100, 1_000, 10_000, 100_000]

    for n in sizes:
        z_np = np.linspace(0.01, 0.95, n).astype(np.float32)
        z_mx = mx.array(z_np)

        # --- MLX ---
        # Warm-up (compile)
        _ = hyp2f1(0.5, 1.0, 1.5, z_mx)
        mx.eval(_)

        t0 = time.perf_counter()
        result_mx = hyp2f1(0.5, 1.0, 1.5, z_mx)
        mx.eval(result_mx)
        t_mlx = time.perf_counter() - t0

        print(f"\n  N = {n:>7,}")
        print(f"    MLX  : {t_mlx*1000:8.2f} ms")

        # --- SciPy ---
        if has_scipy:
            t0 = time.perf_counter()
            result_sp = scipy_hyp2f1(0.5, 1.0, 1.5, z_np.astype(np.float64))
            t_scipy = time.perf_counter() - t0
            print(f"    SciPy: {t_scipy*1000:8.2f} ms")

            # Accuracy
            result_mx_np = np.array(result_mx)
            max_err = np.max(np.abs(result_mx_np - result_sp.astype(np.float32)))
            rel_err = np.max(np.abs(
                (result_mx_np - result_sp.astype(np.float32))
                / np.maximum(np.abs(result_sp.astype(np.float32)), 1e-30)
            ))
            print(f"    Max abs error : {max_err:.2e}")
            print(f"    Max rel error : {rel_err:.2e}")
            print(f"    Speedup       : {t_scipy/t_mlx:.1f}x")


def benchmark_hyp1f1():
    """Benchmark 1F1."""
    try:
        from scipy.special import hyp1f1 as scipy_hyp1f1
        has_scipy = True
    except ImportError:
        has_scipy = False

    print("\n" + "=" * 70)
    print("Benchmark: 1F1(1.0, 2.0, z)")
    print("=" * 70)

    n = 10_000
    z_np = np.linspace(-10.0, 10.0, n).astype(np.float32)
    z_mx = mx.array(z_np)

    # Warm-up
    _ = hyp1f1(1.0, 2.0, z_mx)
    mx.eval(_)

    t0 = time.perf_counter()
    result_mx = hyp1f1(1.0, 2.0, z_mx)
    mx.eval(result_mx)
    t_mlx = time.perf_counter() - t0
    print(f"\n  N = {n:>7,}")
    print(f"    MLX  : {t_mlx*1000:8.2f} ms")

    if has_scipy:
        t0 = time.perf_counter()
        result_sp = scipy_hyp1f1(1.0, 2.0, z_np.astype(np.float64))
        t_scipy = time.perf_counter() - t0
        print(f"    SciPy: {t_scipy*1000:8.2f} ms")

        result_mx_np = np.array(result_mx)
        rel_err = np.max(np.abs(
            (result_mx_np - result_sp.astype(np.float32))
            / np.maximum(np.abs(result_sp.astype(np.float32)), 1e-30)
        ))
        print(f"    Max rel error : {rel_err:.2e}")
        print(f"    Speedup       : {t_scipy/t_mlx:.1f}x")


def benchmark_hyp0f1():
    """Benchmark 0F1."""
    print("\n" + "=" * 70)
    print("Benchmark: 0F1(1.5, z)")
    print("=" * 70)

    n = 10_000
    z_np = np.linspace(-5.0, 5.0, n).astype(np.float32)
    z_mx = mx.array(z_np)

    # Warm-up
    _ = hyp0f1(1.5, z_mx)
    mx.eval(_)

    t0 = time.perf_counter()
    result_mx = hyp0f1(1.5, z_mx)
    mx.eval(result_mx)
    t_mlx = time.perf_counter() - t0
    print(f"\n  N = {n:>7,}")
    print(f"    MLX  : {t_mlx*1000:8.2f} ms")


def main():
    print("mlx-hyp2f1 Benchmark")
    print("Hardware: Apple Silicon GPU via MLX\n")

    benchmark_hyp2f1()
    benchmark_hyp1f1()
    benchmark_hyp0f1()

    print("\n" + "=" * 70)
    print("Done.")
    print("=" * 70)


if __name__ == "__main__":
    main()
