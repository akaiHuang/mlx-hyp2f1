"""
Fused Metal kernels for hypergeometric series.

The pure-MLX series loop (200+ iterations of `term = term * f(a,b,c,n) * z`)
issues 200+ tiny GPU kernels per call -- ~50 ms of dispatch overhead dominates
even at 100k points.  This module fuses the entire ratio-recurrence Taylor
series into a *single* Metal kernel: one threadgroup dispatch, one launch
overhead, one register-resident accumulator per element.

Each thread:
  - reads (a, b, c, z) for its element (broadcasts handled by the caller)
  - runs the Pochhammer-ratio recurrence in registers with early termination
    when |term| < eps * |sum|
  - writes the final scalar to global memory

Real float32 only.  |z| < 0.5 fast path -- the |z| >= 0.5 / Pfaff branches
remain on the original Python path so we don't over-scope.
"""

from __future__ import annotations

import mlx.core as mx


# ---------------------------------------------------------------------------
# 2F1 fused kernel
# ---------------------------------------------------------------------------

_HYP2F1_SRC = r"""
    uint elem = thread_position_in_grid.x;
    if (elem >= n_total) return;

    float a = a_in[elem];
    float b = b_in[elem];
    float c = c_in[elem];
    float z = z_in[elem];

    // Ratio recurrence:
    //   term_{n+1} = term_n * (a+n)(b+n) / ((c+n)(n+1)) * z
    // Accumulator starts at term_0 = 1, sum = 1.
    float term = 1.0f;
    float sum  = 1.0f;
    const float eps = 1e-7f;

    // 500 max iterations covers |z| up to ~0.99 for float32 precision.
    // Early termination on |term| < eps * |sum| means small-|z| points exit
    // after ~20-50 iterations -- 500 is just the safety bound.
    for (uint k = 0; k < 500; ++k) {
        float kf = (float)k;
        float num = (a + kf) * (b + kf);
        float den = (c + kf) * (kf + 1.0f);
        term = term * (num / den) * z;
        sum  = sum + term;

        // Early termination: relative magnitude below float32 precision.
        // metal::fabs is in <metal_stdlib>, included by MLX driver.
        if (metal::fabs(term) < eps * metal::fabs(sum)) {
            break;
        }
    }

    out[elem] = sum;
"""


_HYP2F1_KERNEL = mx.fast.metal_kernel(
    name="hyp2f1_taylor_fused",
    input_names=["a_in", "b_in", "c_in", "z_in", "n_total"],
    output_names=["out"],
    source=_HYP2F1_SRC,
)


def hyp2f1_metal_series(a: mx.array, b: mx.array, c: mx.array,
                        z: mx.array) -> mx.array:
    """
    Fused Metal Taylor series for 2F1.  All four inputs must be the same
    contiguous float32 shape (caller broadcasts).  Valid for |z| < 1.
    """
    assert a.shape == b.shape == c.shape == z.shape
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    c = c.astype(mx.float32)
    z = z.astype(mx.float32)

    # Flatten so the kernel just walks a 1-D grid.
    flat_shape = (a.size,)
    a_f = a.reshape(flat_shape)
    b_f = b.reshape(flat_shape)
    c_f = c.reshape(flat_shape)
    z_f = z.reshape(flat_shape)

    n_total = mx.array(a.size, dtype=mx.uint32)

    # Threadgroup of 256 is a generic safe choice on Apple GPUs.
    tg = min(256, max(1, a.size))
    grid = ((a.size + tg - 1) // tg) * tg  # round up to multiple of tg

    outputs = _HYP2F1_KERNEL(
        inputs=[a_f, b_f, c_f, z_f, n_total],
        grid=(grid, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[flat_shape],
        output_dtypes=[mx.float32],
    )
    return outputs[0].reshape(a.shape)


# ---------------------------------------------------------------------------
# 1F1 fused kernel
# ---------------------------------------------------------------------------

_HYP1F1_SRC = r"""
    uint elem = thread_position_in_grid.x;
    if (elem >= n_total) return;

    float a = a_in[elem];
    float b = b_in[elem];
    float z = z_in[elem];

    float term = 1.0f;
    float sum  = 1.0f;
    const float eps = 1e-7f;

    for (uint k = 0; k < 300; ++k) {
        float kf = (float)k;
        float num = (a + kf);
        float den = (b + kf) * (kf + 1.0f);
        term = term * (num / den) * z;
        sum  = sum + term;
        if (metal::fabs(term) < eps * metal::fabs(sum)) {
            break;
        }
    }

    out[elem] = sum;
"""


_HYP1F1_KERNEL = mx.fast.metal_kernel(
    name="hyp1f1_taylor_fused",
    input_names=["a_in", "b_in", "z_in", "n_total"],
    output_names=["out"],
    source=_HYP1F1_SRC,
)


def hyp1f1_metal_series(a: mx.array, b: mx.array, z: mx.array) -> mx.array:
    """Fused Metal Taylor series for 1F1.  Caller must broadcast first."""
    assert a.shape == b.shape == z.shape
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    z = z.astype(mx.float32)

    flat_shape = (a.size,)
    a_f = a.reshape(flat_shape)
    b_f = b.reshape(flat_shape)
    z_f = z.reshape(flat_shape)
    n_total = mx.array(a.size, dtype=mx.uint32)

    tg = min(256, max(1, a.size))
    grid = ((a.size + tg - 1) // tg) * tg

    outputs = _HYP1F1_KERNEL(
        inputs=[a_f, b_f, z_f, n_total],
        grid=(grid, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[flat_shape],
        output_dtypes=[mx.float32],
    )
    return outputs[0].reshape(a.shape)


# ---------------------------------------------------------------------------
# 0F1 fused kernel
# ---------------------------------------------------------------------------

_HYP0F1_SRC = r"""
    uint elem = thread_position_in_grid.x;
    if (elem >= n_total) return;

    float b = b_in[elem];
    float z = z_in[elem];

    float term = 1.0f;
    float sum  = 1.0f;
    const float eps = 1e-7f;

    for (uint k = 0; k < 300; ++k) {
        float kf = (float)k;
        float den = (b + kf) * (kf + 1.0f);
        term = term * z / den;
        sum  = sum + term;
        if (metal::fabs(term) < eps * metal::fabs(sum)) {
            break;
        }
    }

    out[elem] = sum;
"""


_HYP0F1_KERNEL = mx.fast.metal_kernel(
    name="hyp0f1_taylor_fused",
    input_names=["b_in", "z_in", "n_total"],
    output_names=["out"],
    source=_HYP0F1_SRC,
)


def hyp0f1_metal_series(b: mx.array, z: mx.array) -> mx.array:
    """Fused Metal Taylor series for 0F1.  Caller must broadcast first."""
    assert b.shape == z.shape
    b = b.astype(mx.float32)
    z = z.astype(mx.float32)

    flat_shape = (b.size,)
    b_f = b.reshape(flat_shape)
    z_f = z.reshape(flat_shape)
    n_total = mx.array(b.size, dtype=mx.uint32)

    tg = min(256, max(1, b.size))
    grid = ((b.size + tg - 1) // tg) * tg

    outputs = _HYP0F1_KERNEL(
        inputs=[b_f, z_f, n_total],
        grid=(grid, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[flat_shape],
        output_dtypes=[mx.float32],
    )
    return outputs[0].reshape(b.shape)


# ---------------------------------------------------------------------------
# Availability flag
# ---------------------------------------------------------------------------

def metal_available() -> bool:
    """True if Metal kernels can be dispatched (Apple Silicon GPU present)."""
    try:
        return mx.metal.is_available()
    except Exception:
        return False
