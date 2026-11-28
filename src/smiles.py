"""Per-expiry smile fits: the non-neural baselines.

Each expiry gets its own implied-vol curve, fit to the training quotes of that expiry only:
  - quadratic:  sigma^2(m) = a m^2 + b m + c
  - SVI (raw):  total variance w(k) = a + b (rho (k - mu) + sqrt((k - mu)^2 + s^2)),
                k = log(K / F) the log forward moneyness (Gatheral 2004)

There is no link between expiries, so neither is a surface. `interpolated_iv` fills an
unseen expiry by interpolating total variance sigma^2 T linearly in T at fixed forward
moneyness between the two neighbouring fits.

A fit is a dict {T: (iv_fn, m_lo, m_hi)}: iv_fn maps moneyness m = K/S0 to implied vol, and
[m_lo, m_hi] is the quoted strike range it was fit on.
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.bs_utils import bs_call_norm
from src.config import Q_DIV as Q, R_RATE as R, TOL

MIN_VARIANCE = 1e-4  # floor on fitted implied variance (1% vol), so sqrt is always defined


def _groups(df_train: pd.DataFrame):
    d = df_train.dropna(subset=["market_iv"])
    for T, g in d.groupby(d["T"].round(6)):
        if len(g) > 5 and g["moneyness"].nunique() >= 5:
            yield float(T), g["moneyness"].values, g["market_iv"].values


def fit_quadratics(df_train: pd.DataFrame) -> dict:
    fits = {}
    for T, m, iv in _groups(df_train):
        coef = np.polyfit(m, iv ** 2, 2)
        fits[T] = (lambda x, c=coef: np.sqrt(np.maximum(np.polyval(c, x), MIN_VARIANCE)), m.min(), m.max())
    return fits


def svi_total_variance(params, k: np.ndarray) -> np.ndarray:
    a, b, rho, mu, s = params
    return a + b * (rho * (k - mu) + np.sqrt((k - mu) ** 2 + s ** 2))


def fit_svi(df_train: pd.DataFrame) -> dict:
    """Raw SVI per expiry, least squares on implied vol, best of a few starting points."""
    fits = {}
    lower = [-1.0, 1e-6, -0.999, -1.0, 1e-4]
    upper = [1.0, 5.0, 0.999, 1.0, 2.0]
    for T, m, iv in _groups(df_train):
        k = np.log(m) - (R - Q) * T

        def resid(p):
            return np.sqrt(np.maximum(svi_total_variance(p, k), MIN_VARIANCE * T) / T) - iv

        best = None
        for rho0, s0 in ((-0.5, 0.1), (-0.9, 0.05), (0.0, 0.3)):
            x0 = [max(np.min(iv ** 2 * T) * 0.5, 1e-6), 0.1, rho0, 0.0, s0]
            fit = least_squares(resid, x0, bounds=(lower, upper))
            if best is None or fit.cost < best.cost:
                best = fit
        fits[T] = (lambda x, p=best.x, T=T: np.sqrt(
            np.maximum(svi_total_variance(p, np.log(x) - (R - Q) * T), MIN_VARIANCE * T) / T), m.min(), m.max())
    return fits


def smile_iv(fits: dict, df: pd.DataFrame) -> np.ndarray:
    """Implied vol of each quote from its own expiry's fit; NaN if the expiry was not fit."""
    pred = np.full(len(df), np.nan)
    T_round, m = df["T"].round(6).values, df["moneyness"].values
    for T, (iv_fn, _, _) in fits.items():
        sel = T_round == T
        if sel.any():
            pred[sel] = iv_fn(m[sel])
    return pred


def interpolated_iv(fits: dict, df: pd.DataFrame) -> np.ndarray:
    """Implied vol at expiries without a fit, from the two neighbouring fits (total variance,
    linear in T, fixed forward moneyness). NaN outside the fitted maturity range."""
    Ts = np.array(sorted(fits))
    out = np.full(len(df), np.nan)
    for i, (T, m) in enumerate(zip(df["T"].values, df["moneyness"].values)):
        j = np.searchsorted(Ts, T)
        if j == 0 or j == len(Ts):
            continue  # no neighbour on one side: would be extrapolation
        k = m * np.exp(-(R - Q) * T)
        w = [float(fits[Tn][0](k * np.exp((R - Q) * Tn))) ** 2 * Tn for Tn in (Ts[j - 1], Ts[j])]
        a = (T - Ts[j - 1]) / (Ts[j] - Ts[j - 1])
        out[i] = np.sqrt(((1 - a) * w[0] + a * w[1]) / T)
    return out


def smile_arbitrage(fits: dict, n_grid: int = 200) -> dict:
    """Static-arbitrage check of the per-expiry fits, inside each expiry's quoted strike range.

    Butterfly: second difference of the BS call price in m must be >= 0.
    Calendar : c exp(qT) at fixed forward moneyness k = m exp(-(r-q)T) must not fall with T.
    """
    bf_viol = bf_tot = 0
    for T, (iv_fn, lo, hi) in fits.items():
        m = np.linspace(lo, hi, n_grid)
        c = bs_call_norm(iv_fn(m), m, T)
        dens = (c[2:] - 2 * c[1:-1] + c[:-2]) / (m[1] - m[0]) ** 2
        bf_viol += int((dens < -TOL).sum())
        bf_tot += len(dens)

    cal_viol = cal_tot = 0
    Ts = sorted(fits)
    for T1, T2 in zip(Ts[:-1], Ts[1:]):
        (f1, lo1, hi1), (f2, lo2, hi2) = fits[T1], fits[T2]
        k_lo = max(lo1 * np.exp(-(R - Q) * T1), lo2 * np.exp(-(R - Q) * T2))
        k_hi = min(hi1 * np.exp(-(R - Q) * T1), hi2 * np.exp(-(R - Q) * T2))
        if k_hi <= k_lo:
            continue
        k = np.linspace(k_lo, k_hi, n_grid)
        m1, m2 = k * np.exp((R - Q) * T1), k * np.exp((R - Q) * T2)
        p1 = bs_call_norm(f1(m1), m1, T1) * np.exp(Q * T1)
        p2 = bs_call_norm(f2(m2), m2, T2) * np.exp(Q * T2)
        cal_viol += int((p2 < p1 - TOL).sum())
        cal_tot += len(k)
    return {
        "n_expiries": len(fits),
        "butterfly_viol_pct": 100.0 * bf_viol / max(bf_tot, 1),
        "calendar_viol_pct": 100.0 * cal_viol / max(cal_tot, 1),
    }
