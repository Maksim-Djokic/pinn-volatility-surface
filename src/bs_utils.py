"""Black-Scholes helpers in normalized units (price c = C/S0, strike m = K/S0)."""
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

from src.config import Q_DIV, R_RATE


def bs_call_norm(iv: ArrayLike, m: ArrayLike, T: ArrayLike, r: float = R_RATE, q: float = Q_DIV) -> np.ndarray:
    """Normalized BS call c = C/S0 for strike m = K/S0 (vectorized)."""
    sq = iv * np.sqrt(T)
    d1 = (-np.log(m) + (r - q + 0.5 * iv ** 2) * T) / sq
    d2 = d1 - sq
    return np.exp(-q * T) * norm.cdf(d1) - m * np.exp(-r * T) * norm.cdf(d2)


def vega_norm(iv: ArrayLike, m: ArrayLike, T: ArrayLike, r: float = R_RATE, q: float = Q_DIV) -> np.ndarray:
    """dc/d(sigma) for the normalized call (vectorized)."""
    d1 = (-np.log(m) + (r - q + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    return np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(c_norm: ArrayLike, m: ArrayLike, T: ArrayLike, r: float = R_RATE, q: float = Q_DIV,
                lo: float = 1e-4, hi: float = 3.0, iters: int = 80) -> np.ndarray | float:
    """Black-Scholes implied vol (decimal) from normalized call prices, vectorized.

    Bisection on [lo, hi]: the call price is increasing in vol, so it always converges
    (80 halvings of a width-3 bracket is below 1e-23). NaN where the price is at or below
    intrinsic, non-finite, or above the price at vol = hi (no root in the bracket).
    Scalars in, float out; arrays in, array out.
    """
    c, m, T = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (c_norm, m, T)))
    intrinsic = np.maximum(0.0, np.exp(-q * T) - m * np.exp(-r * T))
    ok = np.isfinite(c) & (c > intrinsic) & (c > 0) & (T > 0)
    a, b = np.full(c.shape, lo), np.full(c.shape, hi)
    with np.errstate(all="ignore"):
        ok &= bs_call_norm(b, m, T, r, q) >= c
        for _ in range(iters):
            mid = 0.5 * (a + b)
            above = bs_call_norm(mid, m, T, r, q) > c
            b = np.where(above, mid, b)
            a = np.where(above, a, mid)
    out = np.where(ok, 0.5 * (a + b), np.nan)
    return float(out) if out.ndim == 0 else out
