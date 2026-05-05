# mlx-hyp2f1

GPU-accelerated hypergeometric functions for Apple MLX.

JAX has `hyp2f1` but PyTorch, CuPy, and MLX do not. This package fills the gap for MLX, providing vectorized implementations that run on Apple Silicon GPU.

## Features

- **`hyp2f1(a, b, c, z)`** -- Gauss hypergeometric function 2F1
- **`hyp1f1(a, b, z)`** -- Confluent (Kummer) hypergeometric function 1F1
- **`hyp0f1(b, z)`** -- Bessel-related hypergeometric function 0F1
- Fully vectorized: compute over arrays of parameters simultaneously on GPU
- Numerically stable via log-gamma Pochhammer symbols
- Analytic continuation for |z| >= 1 using linear transformation formulas
- Pure MLX -- no SciPy runtime dependency

## Installation

```bash
pip install mlx-hyp2f1
```

Or from source:

```bash
git clone https://github.com/akaiHuang/mlx-hyp2f1.git
cd mlx-hyp2f1
pip install -e ".[dev]"
```

## Usage

```python
import mlx.core as mx
from mlx_hyp2f1 import hyp2f1, hyp1f1, hyp0f1

# Scalar
result = hyp2f1(0.5, 1.0, 1.5, 0.3)

# Vectorized over z
z = mx.linspace(0.0, 0.95, 100)
result = hyp2f1(0.5, 1.0, 1.5, z)

# Vectorized over all parameters
a = mx.array([0.5, 1.0, 2.0])
b = mx.array([1.0, 1.5, 0.5])
c = mx.array([1.5, 2.0, 3.0])
z = mx.array([0.3, 0.5, 0.8])
result = hyp2f1(a, b, c, z)

# Confluent hypergeometric (Kummer)
result = hyp1f1(1.0, 2.0, mx.linspace(-5.0, 5.0, 100))

# Bessel-related
result = hyp0f1(1.0, mx.linspace(-10.0, 10.0, 100))
```

### Cosmological growth factor D(a)

```python
import mlx.core as mx
from mlx_hyp2f1 import hyp2f1

def growth_factor(a, omega_m=0.3):
    """Linear growth factor D(a) for flat LCDM."""
    omega_l = 1.0 - omega_m
    x = -omega_l / omega_m * a**3
    return a * hyp2f1(1.0/3.0, 1.0, 11.0/6.0, x)
```

## Benchmark

```bash
python -m mlx_hyp2f1.benchmark
```

Measured on Apple M1 Max (MLX 0.31.1, SciPy 1.16.2, float32 vs float64 reference):

| N         | MLX (ms) | SciPy (ms) | Speedup | Max rel err |
|----------:|---------:|-----------:|--------:|------------:|
|       100 |    52.16 |       0.07 |   0.00x |    8.53e-07 |
|     1,000 |    55.14 |       0.20 |   0.00x |    1.19e-06 |
|    10,000 |    54.46 |       1.75 |   0.03x |    1.51e-06 |
|   100,000 |    58.06 |      17.43 |   0.30x |    1.96e-06 |
| 1,000,000 |   122.20 |     171.85 |   1.41x |           - |
| 5,000,000 |   695.89 |     923.93 |   1.33x |           - |

Break-even with SciPy is around N ~ 1M points -- below that, the GPU dispatch overhead (~50 ms) dominates and SciPy wins. The real benefit appears when `hyp2f1` is called inside a larger MLX graph (e.g. cosmological growth factor inside an MLX-based sampler) so the launch cost amortizes. See [`benchmark_results.md`](benchmark_results.md) for full results, 1F1/0F1 numbers, and accuracy details.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

## Applications

- Cosmological growth factor D(a)
- Beta distribution CDF / PDF
- Angular momentum coupling coefficients
- Legendre / Jacobi / Gegenbauer polynomials
- Scattering amplitudes in quantum mechanics

## License

MIT -- Sheng-Kai Huang
