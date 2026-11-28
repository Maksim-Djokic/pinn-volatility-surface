"""Run from the repo root: python -m src.train"""
import os
import random
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.stats import norm

from src.loss_functions import compute_pinn_loss
from src.pinn_model import OptionPricingPINN

R_RATE = 0.043
Q_DIV = 0.012
LAMBDAS = {"fly": 10.0, "cal": 2.0, "bull": 1.0, "bounds": 1.0}
SPLIT_FRAC = 0.80
SPLIT_SEED = 42


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_quotes(df: pd.DataFrame, seed: int = SPLIT_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random 80/20 split of quotes. Train and test never overlap."""
    df_train = df.sample(frac=SPLIT_FRAC, random_state=seed)
    return df_train, df.drop(df_train.index)


def bs_call_norm(iv: float, m: float, t_val: float, r: float = R_RATE, q: float = Q_DIV) -> float:
    if t_val <= 0.0 or iv <= 0.0:
        return max(0.0, float(np.exp(-q * t_val) - m * np.exp(-r * t_val)))
    vol_sqrt_t = iv * np.sqrt(t_val)
    d1 = (-np.log(m) + (r - q + 0.5 * iv * iv) * t_val) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return float(np.exp(-q * t_val) * norm.cdf(d1) - m * np.exp(-r * t_val) * norm.cdf(d2))


def invert_iv(c_norm: float, m: float, t_val: float, r: float = R_RATE, q: float = Q_DIV) -> float:
    intrinsic = max(0.0, float(np.exp(-q * t_val) - m * np.exp(-r * t_val)))
    if np.isnan(c_norm) or c_norm <= intrinsic + 1e-8 or t_val <= 0.0 or m <= 0.0:
        return np.nan
    try:
        return float(brentq(lambda v: bs_call_norm(v, m, t_val, r, q) - c_norm, 1e-4, 3.0, maxiter=100))
    except Exception:
        return np.nan


def compute_iv_rmse(model: OptionPricingPINN, sub_df: pd.DataFrame, r: float = R_RATE, q: float = Q_DIV) -> float:
    """IV RMSE in vol points (1 vol point = 0.01 of implied vol)."""
    if sub_df.empty:
        return float("nan")
    x_t = torch.tensor(sub_df[["T", "moneyness"]].values, dtype=torch.float32)
    with torch.no_grad():
        preds = model(x_t).numpy().ravel()

    sq_errs = []
    for pred_c, row in zip(preds, sub_df.itertuples()):
        iv_pred = invert_iv(float(pred_c), float(row.moneyness), float(row.T), r, q)
        iv_mkt = invert_iv(float(row.normalized_price), float(row.moneyness), float(row.T), r, q)
        if not np.isnan(iv_pred) and not np.isnan(iv_mkt):
            sq_errs.append((iv_pred - iv_mkt) ** 2)
    return float(100.0 * np.sqrt(np.mean(sq_errs))) if sq_errs else float("nan")


def train(
    df_train: pd.DataFrame,
    is_pinn: bool = True,
    epochs: int = 4000,
    seed: int = SPLIT_SEED,
    n_colloc: int = 2000,
    save_path: str | None = None,
) -> OptionPricingPINN:
    """Train on the quotes in df_train only. `seed` sets the weight init and collocation draws."""
    set_seed(seed)
    device = torch.device("cpu")

    # Collocation domain comes from the training quotes, not the full dataset.
    t_min, t_max = float(df_train["T"].min()), float(df_train["T"].max())
    m_min, m_max = float(df_train["moneyness"].min()), float(df_train["moneyness"].max())

    x_train = torch.tensor(df_train[["T", "moneyness"]].values, dtype=torch.float32, device=device)
    y_train = torch.tensor(df_train[["normalized_price"]].values, dtype=torch.float32, device=device)

    model = OptionPricingPINN(hidden_dim=64, num_layers=4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    active_lambdas = LAMBDAS if is_pinn else {"fly": 0.0, "cal": 0.0, "bull": 0.0, "bounds": 0.0}
    tag = "PINN" if is_pinn else "Base"

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()

        t_col = torch.empty((n_colloc, 1), dtype=torch.float32, device=device).uniform_(t_min, t_max)
        m_col = torch.empty((n_colloc, 1), dtype=torch.float32, device=device).uniform_(m_min, m_max)
        x_colloc = torch.cat([t_col, m_col], dim=1)

        loss, _ = compute_pinn_loss(model, x_train, y_train, x_colloc, r=R_RATE, q=Q_DIV, lambdas=active_lambdas)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 500 == 0 or epoch == epochs:
            model.eval()
            tr_iv_rmse = compute_iv_rmse(model, df_train)
            print(f"[{tag}] Epoch {epoch:4d}/{epochs} | Train IV RMSE: {tr_iv_rmse:.2f} vol pts")

    model.eval()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "seed": seed, "epochs": epochs}, save_path)
    return model


def main():
    df = pd.read_csv("data/options_cache/spy_cleaned.csv")
    df_train, _ = split_quotes(df, SPLIT_SEED)
    train(df_train, is_pinn=False, epochs=4000, seed=SPLIT_SEED, save_path="models/baseline_spy_surface.pth")
    train(df_train, is_pinn=True, epochs=4000, seed=SPLIT_SEED, save_path="models/pinn_spy_surface.pth")


if __name__ == "__main__":
    main()
