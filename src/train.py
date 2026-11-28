"""Training for the unconstrained baseline MLP and the penalized (PINN) network.

Variant names are composed from:  baseline | pinn   [_wide]  [_vega]  [_hard]
    baseline   data loss only
    pinn       data loss + static-arbitrage penalties on collocation points
    _wide      collocation points cover m in [0.6, 1.5] instead of the quoted strike range
    _vega      data loss weighted by 1/vega^2 (approximately an implied-vol-space loss)
    _hard      price floor built into the network output (see OptionPricingPINN), so the
               lower bound and positivity hold by construction instead of by penalty

Defaults: `python -m src.train` (from the repo root) trains `baseline` and `pinn` with init
seed 42 and split seed 42, and writes models/*_spy_surface.pth, the checkpoints the app loads.

IMPORTANT: the train/test split is controlled by --split-seed and is independent of the
initialization seed. Keep it fixed (42) so every model is evaluated on the same test quotes
that app.py shows.
"""
import argparse
import os
import random

import numpy as np
import pandas as pd
import torch

from src.bs_utils import implied_vol, vega_norm
from src.config import CSV_PATH, EPOCHS, LAMBDAS, LR, LR_MIN, MODEL_DIR, N_COLLOCATION, SPLIT_SEED, WIDE_M_RANGE
from src.loss_functions import calculate_penalties, data_loss, get_derivatives
from src.pinn_model import OptionPricingPINN
from src.surface import split_quotes


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def parse_variant(name: str) -> dict[str, bool]:
    parts = name.split("_")
    base, flags = parts[0], set(parts[1:])
    if base not in ("baseline", "pinn"):
        raise ValueError(f"unknown variant '{name}'")
    unknown = flags - {"wide", "vega", "hard"}
    if unknown:
        raise ValueError(f"unknown flags {unknown} in '{name}'")
    if base == "baseline" and "wide" in flags:
        raise ValueError("'wide' collocation only applies to penalized variants")
    return {"penalties": base == "pinn", "wide": "wide" in flags, "vega": "vega" in flags, "hard": "hard" in flags}


def vega_weights(df_train: pd.DataFrame, floor: float) -> np.ndarray:
    """Weights 1/max(vega, floor)^2, normalized to mean 1. Undefined market IVs use 20% for the vega."""
    iv = np.array([implied_vol(c, m, T) for c, m, T in
                   zip(df_train["normalized_price"], df_train["moneyness"], df_train["T"])])
    iv = np.where(np.isfinite(iv), iv, 0.20)
    v = vega_norm(iv, df_train["moneyness"].values, df_train["T"].values)
    w = 1.0 / np.maximum(v, floor) ** 2
    return w / w.mean()


def make_config(variant: str, seed: int, split_seed: int, epochs: int, lr: float, n_col: int,
                vega_floor: float) -> dict:
    cfg = parse_variant(variant)
    return {
        "variant": variant, "seed": seed, "split_seed": split_seed, "epochs": epochs, "lr": lr,
        "n_collocation": n_col, "lambdas": LAMBDAS if cfg["penalties"] else None,
        "wide_collocation": cfg["wide"], "vega_weighted": cfg["vega"],
        "vega_floor": vega_floor if cfg["vega"] else None, "hard_floor": cfg["hard"],
    }


def train_model(variant: str, seed: int = 42, split_seed: int = SPLIT_SEED, epochs: int = EPOCHS, lr: float = LR,
                n_col: int = N_COLLOCATION, vega_floor: float = 0.05, log_every: int = 500,
                df: pd.DataFrame | None = None, df_train: pd.DataFrame | None = None) -> OptionPricingPINN:
    """Train one variant. By default the training quotes are the 80% split of `df`; pass
    `df_train` to train on a different subset (the collocation box still covers all of `df`)."""
    cfg = parse_variant(variant)
    set_seed(seed)
    if df is None:
        df = pd.read_csv(CSV_PATH)
    if df_train is None:
        df_train, _ = split_quotes(df, split_seed)  # test prices never enter training

    X_tr = torch.tensor(df_train[["T", "moneyness"]].values, dtype=torch.float32, requires_grad=True)
    y_tr = torch.tensor(df_train["normalized_price"].values, dtype=torch.float32).unsqueeze(1)
    w_tr = None
    if cfg["vega"]:
        w_tr = torch.tensor(vega_weights(df_train, vega_floor), dtype=torch.float32).unsqueeze(1)

    model = OptionPricingPINN(hard_floor=cfg["hard"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=LR_MIN)

    # Collocation box = the quoted (T, m) range of the whole snapshot. It uses test inputs
    # (T, m) but never test prices.
    T_lo, T_hi = float(df["T"].min()), float(df["T"].max())
    m_lo, m_hi = WIDE_M_RANGE if cfg["wide"] else (float(df["moneyness"].min()), float(df["moneyness"].max()))

    iv_mkt = None
    if log_every:
        iv_mkt = np.array([implied_vol(c, m, T) for c, m, T in
                           zip(df_train["normalized_price"], df_train["moneyness"], df_train["T"])])

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        pred = model(X_tr)
        loss = data_loss(pred, y_tr) if w_tr is None else torch.mean(w_tr * (pred - y_tr) ** 2)

        if cfg["penalties"]:
            T_col = torch.empty(n_col, 1).uniform_(T_lo, T_hi)
            m_col = torch.empty(n_col, 1).uniform_(m_lo, m_hi)
            X_col = torch.cat([T_col, m_col], dim=1).requires_grad_(True)
            c_col = model(X_col)
            dc_dT, dc_dm, d2c_dm2 = get_derivatives(c_col, X_col)
            l_fly, l_cal, l_bull, l_bounds = calculate_penalties(c_col, X_col, dc_dT, dc_dm, d2c_dm2)
            loss = (loss + LAMBDAS["fly"] * l_fly + LAMBDAS["cal"] * l_cal
                    + LAMBDAS["bull"] * l_bull + LAMBDAS["bounds"] * l_bounds)

        loss.backward()
        optimizer.step()
        scheduler.step()

        if log_every and epoch % log_every == 0:
            model.eval()
            with torch.no_grad():
                preds = model(X_tr).numpy().ravel()
            iv_pred = np.array([implied_vol(c, m, T) for c, m, T in
                                zip(preds, df_train["moneyness"], df_train["T"])])
            ok = np.isfinite(iv_pred) & np.isfinite(iv_mkt)
            rmse = float(np.sqrt(np.mean((iv_pred[ok] - iv_mkt[ok]) ** 2)) * 100) if ok.any() else float("nan")
            print(f"[{variant}] seed {seed} epoch {epoch}/{epochs} | train IV RMSE {rmse:.2f} vol pts "
                  f"({ok.mean() * 100:.0f}% of quotes scored)")
            model.train()

    model.eval()
    return model


def save_model(model: OptionPricingPINN, path, config: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["baseline", "pinn"])
    ap.add_argument("--seed", type=int, default=42, help="initialization / collocation seed")
    ap.add_argument("--split-seed", type=int, default=SPLIT_SEED, help="train/test split seed (keep 42)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--n-collocation", type=int, default=N_COLLOCATION)
    ap.add_argument("--vega-floor", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--out-dir", default=str(MODEL_DIR))
    args = ap.parse_args()

    df = pd.read_csv(CSV_PATH)
    for variant in args.variants:
        model = train_model(variant, args.seed, args.split_seed, args.epochs, args.lr,
                            args.n_collocation, args.vega_floor, args.log_every, df)
        cfg = make_config(variant, args.seed, args.split_seed, args.epochs, args.lr,
                          args.n_collocation, args.vega_floor)
        save_model(model, os.path.join(args.out_dir, f"{variant}_spy_surface.pth"), cfg)
        print(f"saved {variant}_spy_surface.pth")


if __name__ == "__main__":
    main()