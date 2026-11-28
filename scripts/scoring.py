"""Scoring shared by eval_iv_rmse, run_seeds and holdout_expiries.

Implied-vol RMSE is only defined where a price has an implied vol, and the networks sometimes
price a quote at or below intrinsic, where it has none. Scoring each model on its own subset
would compare different quotes. So:

  - IV RMSE is computed on the COMMON MASK: quotes where the market and every model in the
    comparison have an implied vol. All models are scored on exactly the same quotes.
  - Coverage reports the share of quotes each model can price in implied vol, and iv_rmse_own
    the IV RMSE over all of those quotes (only comparable between models with equal coverage).
  - Price RMSE in dollars per share covers ALL quotes, so no failure is dropped silently.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.bs_utils import bs_call_norm
from src.config import MODEL_DIR
from src.surface import load_model


def rmse_pts(err) -> float:
    """RMSE of implied-vol errors in vol points (1 = 1% of implied vol)."""
    err = np.asarray(err)
    return float(np.sqrt(np.mean(err ** 2)) * 100.0) if len(err) else float("nan")


def network_prices(model, df: pd.DataFrame) -> np.ndarray:
    x = torch.tensor(df[["T", "moneyness"]].values, dtype=torch.float32)
    with torch.no_grad():
        return model(x).numpy().ravel()


def smile_prices(iv: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    return bs_call_norm(iv, df["moneyness"].values, df["T"].values)


def random_split_networks() -> dict[str, Path]:
    """Every network trained on the random split: the shipped seed-42 pair and models/seeds/*."""
    paths = {f"{v}_seed42": MODEL_DIR / f"{v}_spy_surface.pth" for v in ("baseline", "pinn", "pinn_hard")}
    paths.update({p.stem: p for p in sorted((MODEL_DIR / "seeds").glob("*.pth"))})
    return {k: p for k, p in paths.items() if p.exists()}


def load_networks(paths: dict[str, Path]) -> dict:
    return {k: load_model(p) for k, p in paths.items()}


def score(ivs: dict, prices: dict, df: pd.DataFrame, iv_mkt: np.ndarray, mask: np.ndarray) -> dict:
    """IV RMSE on `mask`, coverage, and price RMSE ($ per share) on all quotes, per model."""
    spot = df["spot"].values
    c_mkt = df["normalized_price"].values
    out = {}
    for name, iv in ivs.items():
        out[name] = {
            "iv_rmse": rmse_pts((iv - iv_mkt)[mask]),
            "iv_rmse_own": rmse_pts((iv - iv_mkt)[np.isfinite(iv) & np.isfinite(iv_mkt)]),
            "coverage": float(np.mean(np.isfinite(iv) & np.isfinite(iv_mkt)) * 100.0),
            "price_rmse_usd": float(np.sqrt(np.mean(((prices[name] - c_mkt) * spot) ** 2))),
        }
    return out


def common_mask(iv_mkt: np.ndarray, ivs: dict) -> np.ndarray:
    mask = np.isfinite(iv_mkt)
    for iv in ivs.values():
        mask &= np.isfinite(iv)
    return mask
