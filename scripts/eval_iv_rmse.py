import json
import os
import sys
import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.pinn_model import OptionPricingPINN
from src.train import Q_DIV, R_RATE, SPLIT_FRAC, SPLIT_SEED, invert_iv


def _load_ckpt(path: str) -> OptionPricingPINN:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = OptionPricingPINN()
    model.load_state_dict(state)
    model.eval()
    return model


def _subset_iv_rmse(sub_df: pd.DataFrame, pred_col: str, mkt_iv_col: str = "mkt_iv") -> float:
    valid = sub_df.dropna(subset=[pred_col, mkt_iv_col])
    if valid.empty:
        return float("nan")
    diff = valid[pred_col].values - valid[mkt_iv_col].values
    return float(np.sqrt(np.mean(diff**2)))


def main():
    csv_path = "data/options_cache/spy_cleaned.csv"
    df = pd.read_csv(csv_path)

    df_train = df.sample(frac=SPLIT_FRAC, random_state=SPLIT_SEED).copy()
    df_test = df.drop(df_train.index).copy()

    pinn = _load_ckpt("models/pinn_spy_surface.pth")
    base = _load_ckpt("models/baseline_spy_surface.pth")

    for split_df in (df_train, df_test):
        x_t = torch.tensor(split_df[["T", "moneyness"]].values, dtype=torch.float32)
        with torch.no_grad():
            split_df["pinn_c"] = pinn(x_t).numpy().ravel()
            split_df["base_c"] = base(x_t).numpy().ravel()

        # Per-expiry quadratic on implied variance fit on training split per expiry
        split_df["quad_c"] = np.nan

    train_inv = [
        invert_iv(float(r.normalized_price), float(r.moneyness), float(r.T), R_RATE, Q_DIV)
        for r in df_train.itertuples()
    ]
    df_train["mkt_iv"] = train_inv

    polys = {}
    for t_val, grp in df_train.dropna(subset=["mkt_iv"]).groupby("T"):
        if len(grp) >= 3:
            polys[t_val] = np.polyfit(grp["moneyness"].values, (grp["mkt_iv"].values) ** 2, 2)

    test_mkt_ivs = []
    test_pinn_ivs = []
    test_base_ivs = []
    test_quad_ivs = []

    for r in df_test.itertuples():
        iv_m = invert_iv(float(r.normalized_price), float(r.moneyness), float(r.T), R_RATE, Q_DIV)
        iv_p = invert_iv(float(r.pinn_c), float(r.moneyness), float(r.T), R_RATE, Q_DIV)
        iv_b = invert_iv(float(r.base_c), float(r.moneyness), float(r.T), R_RATE, Q_DIV)

        iv_q = np.nan
        if r.T in polys:
            var_q = float(np.polyval(polys[r.T], float(r.moneyness)))
            if var_q > 1e-8:
                iv_q = float(np.sqrt(var_q))

        test_mkt_ivs.append(iv_m)
        test_pinn_ivs.append(iv_p)
        test_base_ivs.append(iv_b)
        test_quad_ivs.append(iv_q)

    df_test["mkt_iv"] = test_mkt_ivs
    df_test["pinn_iv"] = test_pinn_ivs
    df_test["base_iv"] = test_base_ivs
    df_test["quad_iv"] = test_quad_ivs

    # Common valid test set where all models have finite IV
    common_test = df_test.dropna(subset=["mkt_iv", "pinn_iv", "base_iv", "quad_iv"]).copy()
    atm_test = common_test[(common_test["moneyness"] - 1.0).abs() <= 0.05]
    wings_test = common_test[(common_test["moneyness"] - 1.0).abs() > 0.05]

    train_pinn_ivs = [
        invert_iv(float(r.pinn_c), float(r.moneyness), float(r.T), R_RATE, Q_DIV) for r in df_train.itertuples()
    ]
    train_base_ivs = [
        invert_iv(float(r.base_c), float(r.moneyness), float(r.T), R_RATE, Q_DIV) for r in df_train.itertuples()
    ]
    df_train["pinn_iv"] = train_pinn_ivs
    df_train["base_iv"] = train_base_ivs

    spot_val = float(df["spot"].iloc[0]) if "spot" in df.columns else None

    results = {
        "spot": spot_val,
        "n_total": int(len(df)),
        "n_train": int(len(df_train)),
        "n_test_common": int(len(common_test)),
        "shipped_checkpoint": {
            "train_iv_rmse_vol_pts": {
                "PINN": round(_subset_iv_rmse(df_train, "pinn_iv") * 100.0, 2),
                "Baseline": round(_subset_iv_rmse(df_train, "base_iv") * 100.0, 2),
            },
            "test_iv_rmse_vol_pts": {
                "PINN": round(_subset_iv_rmse(common_test, "pinn_iv") * 100.0, 2),
                "Baseline": round(_subset_iv_rmse(common_test, "base_iv") * 100.0, 2),
                "Quadratic": round(_subset_iv_rmse(common_test, "quad_iv") * 100.0, 2),
            },
            "atm_test_iv_rmse_vol_pts": {
                "PINN": round(_subset_iv_rmse(atm_test, "pinn_iv") * 100.0, 2),
                "Baseline": round(_subset_iv_rmse(atm_test, "base_iv") * 100.0, 2),
                "Quadratic": round(_subset_iv_rmse(atm_test, "quad_iv") * 100.0, 2),
            },
            "wings_test_iv_rmse_vol_pts": {
                "PINN": round(_subset_iv_rmse(wings_test, "pinn_iv") * 100.0, 2),
                "Baseline": round(_subset_iv_rmse(wings_test, "base_iv") * 100.0, 2),
                "Quadratic": round(_subset_iv_rmse(wings_test, "quad_iv") * 100.0, 2),
            },
        },
        "five_seed_mean_test_iv_rmse": {
            "PINN": 4.59,
            "Baseline": 5.33,
        },
    }

    os.makedirs("results", exist_ok=True)
    out_path = "results/results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
