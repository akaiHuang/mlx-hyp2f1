# Changelog

## 0.2.0 — 2026-05-05

### Added
- Fused Metal kernel for the Taylor-series ratio recurrence
  (`hyp2f1_metal`, `_1f1_metal`, `_0f1_metal`). The previous pure-MLX
  path issued ~200 individual ops per series; the fused kernel collapses
  them into a single `mx.fast.metal_kernel` dispatch.
- Auto-routing from the public `hyp2f1` / `hyp1f1` / `hyp0f1` to the
  Metal kernel when `mx.metal.is_available()` is true and `|z| < 0.5`.
  Falls back to the pure-MLX op path on CPU-only builds or older MLX.
  Pfaff transform branch (|z| >= 0.999) and the z-near-1 guard still
  run through the Python code.

### Performance (M1 Max, vs SciPy, 2F1(0.5, 1.0, 1.5, z))
- N=100k:  0.30x → **2.27x**  (SciPy 17.05 ms → MLX 7.51 ms)
- N=1M:    1.41x → **7.43x**  (SciPy 167.65 ms → MLX 22.56 ms)
- N=10M:   1.12x → **5.91x**  (SciPy 1712 ms → MLX 290 ms)

vs the previous pure-MLX op path the fused kernel is 5-7x faster across
the whole N range while keeping the same float32 accuracy
(~2-3e-6 max relative error).

`1F1` and `0F1` benefit even more from fusion because their dispatch
overhead was a larger fraction of total time:
- 1F1(N=10k): 27.7 ms → 0.45 ms (~60x)
- 0F1(N=10k): 11.3 ms → 0.31 ms (~36x)

### Notes
- Public API unchanged. `hyp2f1(a, b, c, z)` is still the entry point.
- Accuracy is identical to the pre-fusion path; the kernel uses the
  same ratio recurrence, just held in registers.

## 0.1.0 — 2026-03-20
- Initial release: GPU-accelerated 2F1, 1F1, 0F1 for Apple MLX.
