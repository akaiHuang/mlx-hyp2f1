"""
mlx-hyp2f1: GPU-accelerated hypergeometric functions for Apple MLX.

Provides:
    hyp2f1(a, b, c, z)  -- Gauss hypergeometric function 2F1
    hyp1f1(a, b, z)      -- Confluent (Kummer) hypergeometric function 1F1
    hyp0f1(b, z)          -- Bessel-related hypergeometric function 0F1
"""

from mlx_hyp2f1.hypergeometric import hyp2f1, hyp1f1, hyp0f1

__version__ = "0.1.0"
__all__ = ["hyp2f1", "hyp1f1", "hyp0f1"]
