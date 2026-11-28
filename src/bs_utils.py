"""Black-Scholes helpers in normalized units (price c = C/S0, strike m = K/S0)."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

R_RATE = 0.043
Q_DIV = 0.012


def bs_call_norm(iv, m, T, r=R_RATE, q=Q_DIV):
    """Normalized BS call c = C/S0 for strike m = K/S0 (vectorized)."""
    sq = iv * np.sqrt(T)
    d1 = (-np.log(m) + (r - q + 0.5 * iv ** 2) * T) / sq
    d2 = d1 - sq
    return np.exp(-q * T) * norm.cdf(d1) - m * np.exp(-r * T) * norm.cdf(d2)


def vega_norm(iv, m, T, r=R_RATE, q=Q_DIV):
    """dc/d(sigma) for the normalized call (vectorized)."""
    d1 = (-np.log(m) + (r - q + 0.5 * iv ** 2) * T) / (iv * np.sqrt(T))
    return np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(c_norm, m, T, r=R_RATE, q=Q_DIV):
    """Implied vol (decimal) from a normalized call price; NaN if at/below intrinsic or no root."""
    intrinsic = max(0.0, np.exp(-q * T) - m * np.exp(-r * T))
    if not np.isfinite(c_norm) or c_norm <= intrinsic or c_norm <= 0:
        return np.nan
    try:
        return brentq(lambda v: bs_call_norm(v, m, T, r, q) - c_norm, 1e-4, 3.0)
    except (ValueError, RuntimeError):
        return np.nan