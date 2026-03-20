"""
Tests for mlx-hyp2f1 hypergeometric functions.

Validates against scipy.special where available,
and against known analytic values otherwise.
"""

import pytest
import numpy as np
import mlx.core as mx

from mlx_hyp2f1 import hyp2f1, hyp1f1, hyp0f1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def to_np(x: mx.array) -> np.ndarray:
    return np.array(x)


def assert_close(mlx_result, expected, rtol=1e-4, atol=1e-6):
    """Assert MLX result is close to expected (numpy array or scalar)."""
    got = to_np(mlx_result).astype(np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 2F1 tests
# ---------------------------------------------------------------------------

class TestHyp2f1:
    """Tests for Gauss hypergeometric 2F1."""

    def test_z_zero(self):
        """2F1(a,b;c;0) = 1 for all a,b,c."""
        result = hyp2f1(0.5, 1.0, 1.5, 0.0)
        assert_close(result, 1.0, atol=1e-7)

    def test_scalar_small_z(self):
        """2F1(0.5, 1.0; 1.5; 0.3) against scipy."""
        pytest.importorskip("scipy")
        from scipy.special import hyp2f1 as sp_hyp2f1
        expected = sp_hyp2f1(0.5, 1.0, 1.5, 0.3)
        result = hyp2f1(0.5, 1.0, 1.5, 0.3)
        assert_close(result, expected, rtol=1e-5)

    def test_vectorized_z(self):
        """Vectorized over z array."""
        pytest.importorskip("scipy")
        from scipy.special import hyp2f1 as sp_hyp2f1
        z_np = np.linspace(0.01, 0.49, 50).astype(np.float64)
        expected = sp_hyp2f1(0.5, 1.0, 1.5, z_np)
        z_mx = mx.array(z_np.astype(np.float32))
        result = hyp2f1(0.5, 1.0, 1.5, z_mx)
        assert_close(result, expected, rtol=5e-5)

    def test_negative_z(self):
        """2F1 for z < 0 (still |z| < 1)."""
        pytest.importorskip("scipy")
        from scipy.special import hyp2f1 as sp_hyp2f1
        z_np = np.linspace(-0.9, -0.01, 30).astype(np.float64)
        expected = sp_hyp2f1(1.0, 2.0, 3.0, z_np)
        z_mx = mx.array(z_np.astype(np.float32))
        result = hyp2f1(1.0, 2.0, 3.0, z_mx)
        assert_close(result, expected, rtol=1e-4)

    def test_z_near_one(self):
        """2F1 near z=1 using analytic continuation."""
        pytest.importorskip("scipy")
        from scipy.special import hyp2f1 as sp_hyp2f1
        z_np = np.array([0.8, 0.9, 0.95, 0.99], dtype=np.float64)
        expected = sp_hyp2f1(0.5, 1.0, 1.5, z_np)
        z_mx = mx.array(z_np.astype(np.float32))
        result = hyp2f1(0.5, 1.0, 1.5, z_mx)
        # Relaxed tolerance near z=1 due to float32
        assert_close(result, expected, rtol=1e-3)

    def test_known_identity_arcsin(self):
        """
        2F1(1/2, 1/2; 3/2; z^2) = arcsin(z) / z for |z| < 1.
        """
        z_vals = np.array([0.1, 0.3, 0.5, 0.7], dtype=np.float64)
        expected = np.arcsin(z_vals) / z_vals
        z_sq = z_vals ** 2
        z_mx = mx.array(z_sq.astype(np.float32))
        result = hyp2f1(0.5, 0.5, 1.5, z_mx)
        assert_close(result, expected, rtol=5e-5)

    def test_known_identity_log(self):
        """
        2F1(1, 1; 2; -z) = ln(1+z) / z.
        """
        z_vals = np.array([0.1, 0.5, 1.0, 2.0, 5.0], dtype=np.float64)
        expected = np.log(1 + z_vals) / z_vals
        z_mx = mx.array((-z_vals).astype(np.float32))
        result = hyp2f1(1.0, 1.0, 2.0, z_mx)
        assert_close(result, expected, rtol=1e-3)

    def test_broadcast_all_params(self):
        """All four parameters broadcast together."""
        a = mx.array([0.5, 1.0])
        b = mx.array([1.0, 2.0])
        c = mx.array([1.5, 3.0])
        z = mx.array([0.3, 0.4])
        result = hyp2f1(a, b, c, z)
        assert result.shape == (2,)

    def test_cosmological_growth_factor(self):
        """
        D(a) ~ a * 2F1(1/3, 1, 11/6, -OmL/OmM * a^3)
        Smoke test: should not NaN.
        """
        omega_m = 0.3
        omega_l = 0.7
        a_vals = mx.linspace(0.1, 1.0, 20)
        x = -(omega_l / omega_m) * a_vals ** 3
        result = hyp2f1(1.0 / 3.0, 1.0, 11.0 / 6.0, x)
        result_np = to_np(result)
        assert not np.any(np.isnan(result_np)), "Growth factor produced NaN"
        assert np.all(np.isfinite(result_np)), "Growth factor produced Inf"


# ---------------------------------------------------------------------------
# 1F1 tests
# ---------------------------------------------------------------------------

class TestHyp1f1:
    """Tests for confluent (Kummer) hypergeometric 1F1."""

    def test_z_zero(self):
        """1F1(a; b; 0) = 1."""
        result = hyp1f1(1.0, 2.0, 0.0)
        assert_close(result, 1.0, atol=1e-7)

    def test_a_zero(self):
        """1F1(0; b; z) = 1 for all z."""
        z_mx = mx.array([0.5, 1.0, 5.0, -3.0])
        result = hyp1f1(0.0, 2.0, z_mx)
        assert_close(result, np.ones(4), atol=1e-5)

    def test_known_exp(self):
        """1F1(a; a; z) = exp(z)."""
        z_np = np.linspace(-3.0, 3.0, 20).astype(np.float64)
        expected = np.exp(z_np)
        z_mx = mx.array(z_np.astype(np.float32))
        result = hyp1f1(2.0, 2.0, z_mx)
        assert_close(result, expected, rtol=1e-4)

    def test_vs_scipy(self):
        """Compare with scipy for a range of z."""
        pytest.importorskip("scipy")
        from scipy.special import hyp1f1 as sp_hyp1f1
        z_np = np.linspace(-5.0, 5.0, 50).astype(np.float64)
        expected = sp_hyp1f1(1.0, 2.0, z_np)
        z_mx = mx.array(z_np.astype(np.float32))
        result = hyp1f1(1.0, 2.0, z_mx)
        assert_close(result, expected, rtol=1e-4)

    def test_broadcast(self):
        """Parameters broadcast together."""
        a = mx.array([1.0, 2.0, 3.0])
        b = mx.array([2.0, 3.0, 4.0])
        z = mx.array([0.5, 1.0, 1.5])
        result = hyp1f1(a, b, z)
        assert result.shape == (3,)


# ---------------------------------------------------------------------------
# 0F1 tests
# ---------------------------------------------------------------------------

class TestHyp0f1:
    """Tests for 0F1."""

    def test_z_zero(self):
        """0F1(; b; 0) = 1."""
        result = hyp0f1(1.5, 0.0)
        assert_close(result, 1.0, atol=1e-7)

    def test_bessel_relation(self):
        """
        J_0(x) = 0F1(; 1; -x^2/4).
        """
        from scipy.special import j0
        x_np = np.linspace(0.1, 5.0, 30).astype(np.float64)
        expected = j0(x_np)
        z_np = -x_np ** 2 / 4.0
        z_mx = mx.array(z_np.astype(np.float32))
        result = hyp0f1(1.0, z_mx)
        assert_close(result, expected, rtol=1e-4)

    def test_vs_scipy(self):
        """Compare with scipy.special.hyp0f1."""
        pytest.importorskip("scipy")
        from scipy.special import hyp0f1 as sp_hyp0f1
        z_np = np.linspace(-5.0, 5.0, 50).astype(np.float64)
        expected = sp_hyp0f1(1.5, z_np)
        z_mx = mx.array(z_np.astype(np.float32))
        result = hyp0f1(1.5, z_mx)
        assert_close(result, expected, rtol=1e-4)

    def test_broadcast(self):
        """b and z broadcast."""
        b = mx.array([1.0, 2.0, 3.0])
        z = mx.array([0.5, 1.0, 1.5])
        result = hyp0f1(b, z)
        assert result.shape == (3,)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Numerical edge cases."""

    def test_large_array(self):
        """Smoke test with 10k elements -- should not OOM or NaN."""
        z = mx.linspace(0.01, 0.95, 10000)
        result = hyp2f1(0.5, 1.0, 1.5, z)
        result_np = to_np(result)
        assert not np.any(np.isnan(result_np))

    def test_integer_params(self):
        """Integer parameters should work (Python int input)."""
        result = hyp2f1(1, 1, 2, 0.5)
        # 2F1(1,1;2;z) = -ln(1-z)/z
        expected = -np.log(0.5) / 0.5
        assert_close(result, expected, rtol=1e-4)

    def test_1f1_moderate_z(self):
        """1F1 for moderate z values should be stable."""
        z = mx.linspace(-20.0, 20.0, 100)
        result = hyp1f1(1.0, 2.0, z)
        result_np = to_np(result)
        assert np.all(np.isfinite(result_np))
