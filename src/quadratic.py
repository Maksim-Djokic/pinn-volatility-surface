"""Per-expiry quadratic in implied variance: the non-neural baseline.

Each expiry gets its own curve sigma^2(m) = a m^2 + b m + c, fit to the market implied vols.
There is no link between expiries, so it is not a surface; `interpolated_iv` fills an unseen
expiry by interpolating total variance between its neighbours.
"""
import numpy as np

from src.bs_utils import bs_call_norm
from src.config import Q_DIV as Q, R_RATE as R, TOL


def fit_quadratics(df_train):
    """Per-expiry quadratic in moneyness on implied variance, fit on the TRAIN split only."""
    fits = {}
    d = df_train.dropna(subset=["market_iv"])
    for T_val, g in d.groupby(d["T"].round(6)):
        if len(g) <= 3 or g["moneyness"].nunique() < 3:
            continue
        coef = np.polyfit(g["moneyness"], g["market_iv"] ** 2, 2)
        fits[float(T_val)] = (coef, float(g["moneyness"].min()), float(g["moneyness"].max()))
    return fits


def quadratic_iv(fits, df):
    pred = np.full(len(df), np.nan)
    T_round = df["T"].round(6).values
    m = df["moneyness"].values
    for T_val, (coef, _, _) in fits.items():
        sel = T_round == T_val
        if sel.any():
            pred[sel] = np.sqrt(np.clip(np.polyval(coef, m[sel]), 1e-4, None))
    return pred


def quadratic_arbitrage(fits, n_grid=200):
    """Static-arbitrage check of the per-expiry fits, inside each expiry's quoted strike range.

    Butterfly: second difference of the BS call price in m must be >= 0.
    Calendar : c * exp(qT) at fixed forward moneyness k = m * exp(-(r-q)T) must not fall with T.
    """
    bf_viol = bf_tot = 0
    for T_val, (coef, lo, hi) in fits.items():
        m = np.linspace(lo, hi, n_grid)
        h = m[1] - m[0]
        iv = np.sqrt(np.clip(np.polyval(coef, m), 1e-4, None))
        c = bs_call_norm(iv, m, T_val)
        dens = (c[2:] - 2 * c[1:-1] + c[:-2]) / h ** 2
        bf_viol += int((dens < -TOL).sum())
        bf_tot += len(dens)

    cal_viol = cal_tot = 0
    Ts = sorted(fits)
    for T1, T2 in zip(Ts[:-1], Ts[1:]):
        (c1, lo1, hi1), (c2, lo2, hi2) = fits[T1], fits[T2]
        k_lo = max(lo1 * np.exp(-(R - Q) * T1), lo2 * np.exp(-(R - Q) * T2))
        k_hi = min(hi1 * np.exp(-(R - Q) * T1), hi2 * np.exp(-(R - Q) * T2))
        if k_hi <= k_lo:
            continue
        k = np.linspace(k_lo, k_hi, n_grid)
        m1, m2 = k * np.exp((R - Q) * T1), k * np.exp((R - Q) * T2)
        iv1 = np.sqrt(np.clip(np.polyval(c1, m1), 1e-4, None))
        iv2 = np.sqrt(np.clip(np.polyval(c2, m2), 1e-4, None))
        p1 = bs_call_norm(iv1, m1, T1) * np.exp(Q * T1)
        p2 = bs_call_norm(iv2, m2, T2) * np.exp(Q * T2)
        cal_viol += int((p2 < p1 - TOL).sum())
        cal_tot += len(k)
    return {
        "n_expiries": len(fits),
        "butterfly_viol_pct": 100.0 * bf_viol / max(bf_tot, 1),
        "calendar_viol_pct": 100.0 * cal_viol / max(cal_tot, 1),
    }


def interpolated_iv(fits, df):
    """Implied vol at unseen expiries from the two neighbouring quadratic fits."""
    Ts = np.array(sorted(fits))
    out = np.full(len(df), np.nan)
    for i, (T, m) in enumerate(zip(df["T"].values, df["moneyness"].values)):
        j = np.searchsorted(Ts, T)
        if j == 0 or j == len(Ts):
            continue  # no neighbour on one side: would be extrapolation
        k = m * np.exp(-(R - Q) * T)
        w = []
        for Tn in (Ts[j - 1], Ts[j]):
            m_n = k * np.exp((R - Q) * Tn)
            w.append(max(np.polyval(fits[Tn][0], m_n), 1e-4) * Tn)
        a = (T - Ts[j - 1]) / (Ts[j] - Ts[j - 1])
        out[i] = np.sqrt(((1 - a) * w[0] + a * w[1]) / T)
    return out
