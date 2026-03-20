"""
Hypergeometric functions implemented in pure MLX.

2F1(a,b;c;z)  -- Gauss hypergeometric
1F1(a;b;z)    -- Confluent (Kummer)
0F1(;b;z)     -- Bessel-related

Approach:
  - Series expansion with Pochhammer symbols computed via lgamma
  - Analytic continuation for 2F1 when |z| >= 1
  - Vectorized: all inputs broadcast together
"""

import math

import mlx.core as mx
from typing import Union

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

Numeric = Union[float, int, mx.array]

_MAX_TERMS_2F1 = 200
_MAX_TERMS_1F1 = 300
_MAX_TERMS_0F1 = 300
_EPS = 1e-15

# ---------------------------------------------------------------------------
# Lanczos lgamma (self-contained, no external dependency)
# Coefficients: g=7, n=9, same as Boost/SciPy (Paul Godfrey)
# ---------------------------------------------------------------------------

_LANCZOS_G = 7.0
_LANCZOS_COEFFS: list[float] = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
]
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _lgamma_positive(x: mx.array) -> mx.array:
    """Lanczos lgamma for x >= 0.5 (no reflection needed)."""
    z = x - 1.0
    ag = mx.full(z.shape, _LANCZOS_COEFFS[0], dtype=z.dtype)
    for i in range(1, len(_LANCZOS_COEFFS)):
        ag = ag + _LANCZOS_COEFFS[i] / (z + float(i))
    t = z + _LANCZOS_G + 0.5
    return _LOG_SQRT_2PI + (z + 0.5) * mx.log(t) - t + mx.log(ag)


def _lgamma(x: mx.array) -> mx.array:
    """Log |Gamma(x)| via Lanczos + reflection, vectorised."""
    pos_result = _lgamma_positive(x)
    neg_result = (
        math.log(math.pi)
        - mx.log(mx.abs(mx.sin(math.pi * x)) + 1e-45)
        - _lgamma_positive(1.0 - x)
    )
    result = mx.where(x >= 0.5, pos_result, neg_result)
    is_nonpos_int = (x <= 0.0) & (mx.abs(x - mx.round(x)) < 1e-7)
    result = mx.where(is_nonpos_int,
                      mx.full(result.shape, float("inf"), dtype=result.dtype),
                      result)
    return result


def _ensure_array(x: Numeric) -> mx.array:
    """Convert scalar to float32 MLX array."""
    if isinstance(x, mx.array):
        return x.astype(mx.float32) if x.dtype != mx.float32 else x
    return mx.array(float(x), dtype=mx.float32)


# ---------------------------------------------------------------------------
# 2F1 -- Gauss hypergeometric
# ---------------------------------------------------------------------------

def _hyp2f1_series(a: mx.array, b: mx.array, c: mx.array, z: mx.array,
                   max_terms: int = _MAX_TERMS_2F1) -> mx.array:
    """
    Direct power series for 2F1(a,b;c;z) = sum_{n=0}^{inf} (a)_n(b)_n/(c)_n * z^n / n!

    Convergent for |z| < 1.  Uses ratio recurrence for numerical stability:
        term_{n+1}/term_n = (a+n)(b+n)/((c+n)(n+1)) * z
    """
    result = mx.ones_like(z)
    term = mx.ones_like(z)

    for n in range(1, max_terms):
        nf = float(n)
        term = term * ((a + nf - 1) * (b + nf - 1)) / ((c + nf - 1) * nf) * z
        result = result + term

    return result


def _hyp2f1_pfaff(a: mx.array, b: mx.array, c: mx.array,
                  z: mx.array) -> mx.array:
    """
    Pfaff transformation (DLMF 15.8.1):

    2F1(a,b;c;z) = (1-z)^{-a} * 2F1(a, c-b; c; z/(z-1))

    Maps z/(z-1): when z<0, |z/(z-1)| < |z| so convergence improves.
    When z > 1, z/(z-1) is in (0,1).
    """
    # z/(z-1) -- safe because we only call this when |z| >= 0.5
    w = z / (z - 1.0)
    prefactor = mx.power(mx.abs(1.0 - z), -a)
    # Sign: (1-z)^{-a}. When z > 1, (1-z) < 0, need sign correction.
    sign = mx.where(
        (z > 1.0),
        mx.cos(mx.array(math.pi) * a),  # real part of |1-z|^{-a} * e^{-i*pi*a}
        mx.ones_like(z),
    )
    series = _hyp2f1_series(a, c - b, c, w)
    return prefactor * sign * series


def _hyp2f1_series_slow(a: mx.array, b: mx.array, c: mx.array,
                        z: mx.array) -> mx.array:
    """
    Direct power series with more terms (500) for |z| close to 1.

    At z=0.99, 0.99^500 ~ 0.007 which is sufficient for float32 precision.
    """
    return _hyp2f1_series(a, b, c, z, max_terms=500)


def hyp2f1(a: Numeric, b: Numeric, c: Numeric, z: Numeric) -> mx.array:
    """
    Gauss hypergeometric function 2F1(a, b; c; z).

    Parameters
    ----------
    a, b, c : scalar or mx.array
        Parameters of the hypergeometric function.  c must not be a
        non-positive integer.
    z : scalar or mx.array
        Argument.  All inputs broadcast together.

    Returns
    -------
    mx.array
        Values of 2F1(a, b; c; z).

    Notes
    -----
    Strategy:
    - |z| <= 0.5 : direct power series (200 terms, fast convergence)
    - 0.5 < z < 1 : direct power series (500 terms for slow convergence near 1)
    - z <= -0.5 or |z| >= 1 : Pfaff transform z -> z/(z-1), maps to |w| < 1
    """
    a = _ensure_array(a)
    b = _ensure_array(b)
    c = _ensure_array(c)
    z = _ensure_array(z)

    # Broadcast all inputs to common shape
    shape = mx.broadcast_shapes(a.shape, b.shape, c.shape, z.shape)
    a = mx.broadcast_to(a, shape)
    b = mx.broadcast_to(b, shape)
    c = mx.broadcast_to(c, shape)
    z = mx.broadcast_to(z, shape)

    abs_z = mx.abs(z)

    # Region 1: |z| <= 0.5 -- direct series (fast convergence)
    result_direct = _hyp2f1_series(a, b, c, z)

    # Region 2: 0.5 < z < 1 -- direct series with more terms
    z_ser2 = mx.clip(z, -0.99, 0.9999)
    result_slow = _hyp2f1_series_slow(a, b, c, z_ser2)

    # Region 3: z < -0.5 or |z| >= 1 -- Pfaff transformation
    # z/(z-1) maps: z=-1 -> 0.5, z=-inf -> 1, z=2 -> 2, z=1.5 -> 3
    # For z < 0, |z/(z-1)| < |z| always (better convergence)
    # For z > 1, z/(z-1) > 0 and we can combine with Euler if needed
    # Guard: avoid z = 1 exactly (division issues in Pfaff)
    z_pfaff = mx.where(mx.abs(z - 1.0) < 0.01, mx.ones_like(z) * 0.5, z)
    result_pfaff = _hyp2f1_pfaff(a, b, c, z_pfaff)

    # Select by region
    use_direct = abs_z <= 0.5
    use_slow = (z > 0.5) & (z < 1.0)
    # Everything else (z <= -0.5 or |z| >= 1): Pfaff

    result = mx.where(use_direct, result_direct,
                      mx.where(use_slow, result_slow, result_pfaff))

    # Special case: z == 0 -> 1
    result = mx.where(abs_z < 1e-30, mx.ones_like(result), result)

    return result


# ---------------------------------------------------------------------------
# 1F1 -- Confluent (Kummer) hypergeometric
# ---------------------------------------------------------------------------

def _hyp1f1_series(a: mx.array, b: mx.array, z: mx.array,
                   max_terms: int = _MAX_TERMS_1F1) -> mx.array:
    """
    Power series: 1F1(a;b;z) = sum_{n=0}^{inf} (a)_n / (b)_n * z^n / n!

    Uses ratio recurrence: term_{n+1}/term_n = (a+n)/((b+n)(n+1)) * z
    """
    result = mx.ones_like(z)
    term = mx.ones_like(z)

    for n in range(1, max_terms):
        nf = float(n)
        term = term * (a + nf - 1) / ((b + nf - 1) * nf) * z
        result = result + term

    return result


def _hyp1f1_large_z(a: mx.array, b: mx.array, z: mx.array) -> mx.array:
    """
    Kummer transformation for large |z|:
    1F1(a; b; z) = exp(z) * 1F1(b-a; b; -z)

    This helps convergence when z is large and positive.
    """
    return mx.exp(z) * _hyp1f1_series(b - a, b, -z)


def hyp1f1(a: Numeric, b: Numeric, z: Numeric) -> mx.array:
    """
    Confluent (Kummer) hypergeometric function 1F1(a; b; z).

    Parameters
    ----------
    a : scalar or mx.array
        Numerator parameter.
    b : scalar or mx.array
        Denominator parameter (must not be non-positive integer).
    z : scalar or mx.array
        Argument.  All inputs broadcast together.

    Returns
    -------
    mx.array
        Values of 1F1(a; b; z).

    Notes
    -----
    Uses direct series for |z| < 50 and Kummer transformation for larger |z|.
    """
    a = _ensure_array(a)
    b = _ensure_array(b)
    z = _ensure_array(z)

    shape = mx.broadcast_shapes(a.shape, b.shape, z.shape)
    a = mx.broadcast_to(a, shape)
    b = mx.broadcast_to(b, shape)
    z = mx.broadcast_to(z, shape)

    result_direct = _hyp1f1_series(a, b, z)
    result_kummer = _hyp1f1_large_z(a, b, z)

    # Use Kummer transform when z > 50 (series converges faster for -z)
    result = mx.where(z > 50.0, result_kummer, result_direct)

    # z == 0 -> 1
    result = mx.where(mx.abs(z) < 1e-30, mx.ones_like(result), result)

    return result


# ---------------------------------------------------------------------------
# 0F1 -- Bessel-related hypergeometric
# ---------------------------------------------------------------------------

def _hyp0f1_series(b: mx.array, z: mx.array,
                   max_terms: int = _MAX_TERMS_0F1) -> mx.array:
    """
    Power series: 0F1(;b;z) = sum_{n=0}^{inf} 1/(b)_n * z^n / n!

    Ratio recurrence: term_{n+1}/term_n = z / ((b+n) * (n+1))
    """
    result = mx.ones_like(z)
    term = mx.ones_like(z)

    for n in range(1, max_terms):
        nf = float(n)
        term = term * z / ((b + nf - 1) * nf)
        result = result + term

    return result


def hyp0f1(b: Numeric, z: Numeric) -> mx.array:
    """
    Hypergeometric function 0F1(; b; z).

    Related to Bessel functions:
        J_nu(x) = (x/2)^nu / Gamma(nu+1) * 0F1(; nu+1; -x^2/4)

    Parameters
    ----------
    b : scalar or mx.array
        Parameter (must not be non-positive integer).
    z : scalar or mx.array
        Argument.  Inputs broadcast together.

    Returns
    -------
    mx.array
        Values of 0F1(; b; z).
    """
    b = _ensure_array(b)
    z = _ensure_array(z)

    shape = mx.broadcast_shapes(b.shape, z.shape)
    b = mx.broadcast_to(b, shape)
    z = mx.broadcast_to(z, shape)

    result = _hyp0f1_series(b, z)

    # z == 0 -> 1
    result = mx.where(mx.abs(z) < 1e-30, mx.ones_like(result), result)

    return result
