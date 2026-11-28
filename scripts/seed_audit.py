import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.loss_functions import get_derivatives
from src.pinn_model import OptionPricingPINN
from src.train import Q_DIV, R_RATE, SPLIT_FRAC, compute_iv_rmse, set_seed, train


def audit_model(model: OptionPricingPINN, audit_grid: torch.Tensor) -> tuple[int, int, int, int, int]:
    c = model(audit_grid)
    dc_dt, dc_dm, d2c_dm2 = get_derivatives(c, audit_grid)

    t_ten = audit_grid[:, 0:1]
    m_ten = audit_grid[:, 1:2]

    fly = int((d2c_dm2 < 0).sum().item())
    numerator = dc_dt + Q_DIV * c + (R_RATE - Q_DIV) * m_ten * dc_dm
    cal = int((numerator < 0).sum().item())
    bull = int(((dc_dm < -torch.exp(-R_RATE * t_ten)) | (dc_dm > 0)).sum().item())

    intrinsic = torch.clamp(torch.exp(-Q_DIV * t_ten) - m_ten * torch.exp(-R_RATE * t_ten), min=0.0)
    price_viol = int(((c < 0) | (c < intrinsic)).sum().item())

    denom = (m_ten**2) * d2c_dm2
    sig_invalid = int(((denom <= 0) | (numerator < 0)).sum().item())
    return fly, cal, bull, price_viol, sig_invalid


def main():
    df = pd.read_csv("data/options_cache/spy_cleaned.csv")
    s0 = float(df["spot"].iloc[0])
    t_min, t_max = float(df["T"].min()), float(df["T"].max())
    m_min, m_max = float(df["moneyness"].min()), float(df["moneyness"].max())

    print(f"Loaded dataset: {len(df)} quotes | Spot: ${s0:.2f}")
    print(f"Domain: T in [{t_min:.4f}, {t_max:.4f}], m in [{m_min:.4f}, {m_max:.4f}]")

    t_grid = torch.linspace(t_min, t_max, 100)
    m_grid = torch.linspace(m_min, m_max, 100)
    t_mesh, m_mesh = torch.meshgrid(t_grid, m_grid, indexing="ij")
    audit_grid = torch.cat([t_mesh.reshape(-1, 1), m_mesh.reshape(-1, 1)], dim=1).requires_grad_(True)

    saved_base = OptionPricingPINN()
    saved_base.load_state_dict(torch.load("models/baseline_spy_surface.pth", weights_only=True)["model_state_dict"])
    saved_base.eval()

    saved_pinn = OptionPricingPINN()
    saved_pinn.load_state_dict(torch.load("models/pinn_spy_surface.pth", weights_only=True)["model_state_dict"])
    saved_pinn.eval()

    print("\n=== SAVED WEIGHTS AUDIT (models/*.pth) ===")
    for inst, name in [(saved_base, "Baseline"), (saved_pinn, "PINN")]:
        fl, cl, bl, pv, si = audit_model(inst, audit_grid)
        print(f"Saved {name:8s} -> Butterfly: {fl:4d} | Calendar: {cl:4d} | Bull: {bl:4d} | Price Bounds: {pv:4d} | Sig_loc Invalid: {si:4d}")

    seeds = [42, 101, 2024, 7, 99]
    metrics = {
        "Base": {"fly": [], "cal": [], "bull": [], "bounds": [], "sig": [], "iv_rmse": []},
        "PINN": {"fly": [], "cal": [], "bull": [], "bounds": [], "sig": [], "iv_rmse": []},
    }

    print(f"\n=== BENCHMARKING ACROSS {len(seeds)} SEEDS ===")
    for seed in seeds:
        set_seed(seed)
        df_train = df.sample(frac=SPLIT_FRAC, random_state=seed)
        df_test = df.drop(df_train.index)

        base_m = train(is_pinn=False, epochs=1500, seed=seed)
        pinn_m = train(is_pinn=True, epochs=1500, seed=seed)

        for mod, name in [(base_m, "Base"), (pinn_m, "PINN")]:
            fl, cl, bl, pv, si = audit_model(mod, audit_grid)
            rmse = compute_iv_rmse(mod, df_test)
            metrics[name]["fly"].append(fl)
            metrics[name]["cal"].append(cl)
            metrics[name]["bull"].append(bl)
            metrics[name]["bounds"].append(pv)
            metrics[name]["sig"].append(si)
            metrics[name]["iv_rmse"].append(rmse)
            print(f"Seed {seed:5d} | {name:4s} -> Fly: {fl:4d} | Cal: {cl:4d} | Bull: {bl:4d} | Bounds: {pv:4d} | SigInv: {si:4d} | IV RMSE: {rmse:.6f}")

    print("\n=== AGGREGATED METRICS (MEAN ± STD) ===")
    for name in ["Base", "PINN"]:
        print(f"--- {name} ---")
        for k in ["fly", "cal", "bull", "bounds", "sig", "iv_rmse"]:
            arr = np.array(metrics[name][k], dtype=float)
            print(f"{k:8s}: {np.nanmean(arr):.4f} ± {np.nanstd(arr):.4f}")

    print("\n=== PAIRED WILCOXON TEST RESULTS ===")
    for k in ["fly", "cal", "bull", "bounds", "sig", "iv_rmse"]:
        b_vals = np.array(metrics["Base"][k], dtype=float)
        p_vals = np.array(metrics["PINN"][k], dtype=float)
        mask = ~np.isnan(b_vals) & ~np.isnan(p_vals)
        diffs = b_vals[mask] - p_vals[mask]
        if np.all(diffs == 0):
            print(f"{k:8s}: Identical across all runs (Zero variance difference)")
        elif np.sum(mask) >= 5:
            _, pval = wilcoxon(b_vals[mask], p_vals[mask])
            print(f"{k:8s}: Base Mean={np.mean(b_vals[mask]):.4f} vs PINN Mean={np.mean(p_vals[mask]):.4f} | p-value={pval:.4e}")


if __name__ == "__main__":
    main()
