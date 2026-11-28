"""Shared by evaluation, the seed study and the app: data split, checkpoint loading,
autograd derivatives of a fitted surface, static-arbitrage residuals and Dupire local vol.

Notation: c = C / S0 (normalized call price), m = K / S0, T in years.
"""
import numpy as np
import pandas as pd
import torch

from src.bs_utils import implied_vol
from src.config import GRID_N, Q_DIV, R_RATE, SPLIT_FRAC, SPLIT_SEED, TOL
from src.loss_functions import get_derivatives
from src.pinn_model import OptionPricingPINN


def split_quotes(df: pd.DataFrame, seed: int = SPLIT_SEED):
    """Random 80/20 split of quotes into (train, test). The two never overlap."""
    df_train = df.sample(frac=SPLIT_FRAC, random_state=seed)
    return df_train, df.drop(df_train.index)


def load_model(path) -> OptionPricingPINN:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = OptionPricingPINN(hard_floor=ckpt.get("config", {}).get("hard_floor", False))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def derivatives(model, T: np.ndarray, m: np.ndarray, dtype=torch.float32):
    """c, dc/dT, dc/dm, d2c/dm2 at the points (T, m), as flat numpy arrays."""
    x = torch.tensor(np.column_stack([np.ravel(T), np.ravel(m)]), dtype=dtype, requires_grad=True)
    with torch.enable_grad():
        c = model(x)
        c_T, c_m, c_mm = get_derivatives(c, x)
    return tuple(t.detach().numpy().ravel() for t in (c, c_T, c_m, c_mm))


def residuals(T, m, c, c_T, c_m, c_mm, r=R_RATE, q=Q_DIV) -> dict:
    """Static no-arbitrage conditions written as residual >= 0. Negative residual = violation."""
    lower = np.maximum(0.0, np.exp(-q * T) - m * np.exp(-r * T))
    return {
        "butterfly": c_mm,                                # risk-neutral density >= 0
        "calendar": c_T + q * c + (r - q) * m * c_m,      # Dupire numerator >= 0
        "bull_upper": -c_m,                               # call price falls with strike
        "bull_lower": c_m + np.exp(-r * T),               # ... but not faster than the discount factor
        "price_bound": c - lower,                         # no-arbitrage lower bound on the price
        "price_upper": np.exp(-q * T) - c,                # a call is worth at most the discounted stock
    }


def grid(T_lo, T_hi, m_lo, m_hi, n=GRID_N):
    T_mesh, m_mesh = np.meshgrid(np.linspace(T_lo, T_hi, n), np.linspace(m_lo, m_hi, n))
    return T_mesh, m_mesh


def violation_rates(model, T_lo, T_hi, m_lo, m_hi, n=GRID_N) -> dict:
    """Percent of an n x n grid where each condition is violated (residual below -TOL)."""
    T_mesh, m_mesh = grid(T_lo, T_hi, m_lo, m_hi, n)
    T, m = T_mesh.ravel(), m_mesh.ravel()
    res = residuals(T, m, *derivatives(model, T, m))
    return {k: float((v < -TOL).mean() * 100.0) for k, v in res.items()}


def local_vol(m, c, c_T, c_m, c_mm, r=R_RATE, q=Q_DIV, min_denominator=1e-6):
    """Dupire local vol in normalized variables:

        sigma_loc^2 = 2 (dc/dT + q c + (r - q) m dc/dm) / (m^2 d2c/dm2)

    NaN where the numerator is not positive (calendar arbitrage) or the denominator is at
    or below `min_denominator` (no density). Invalid nodes are masked, never clipped.
    """
    numerator = 2.0 * (c_T + q * c + (r - q) * m * c_m)
    denominator = m ** 2 * c_mm
    valid = (numerator > 0) & (denominator > min_denominator)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.where(valid, numerator / denominator, np.nan))


def model_iv(model, df: pd.DataFrame) -> np.ndarray:
    """Black-Scholes implied vol of the model price at each quote; NaN where undefined."""
    x = torch.tensor(df[["T", "moneyness"]].values, dtype=torch.float32)
    with torch.no_grad():
        c = model(x).numpy().ravel()
    return implied_vol(c, df["moneyness"].values, df["T"].values)


def market_iv(df: pd.DataFrame) -> np.ndarray:
    return implied_vol(df["normalized_price"].values, df["moneyness"].values, df["T"].values)
