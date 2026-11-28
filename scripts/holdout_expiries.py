"""Held-out-expiry test: can each model price a maturity it has never seen?

The random 80/20 split only tests interpolation between quotes of the same expiries, where a
per-expiry quadratic wins easily. Here six whole expiries (every third interior one) are
removed from training. Every model is then scored on those expiries:

  - Baseline MLP and penalized network, trained on the other 13 expiries (all their quotes)
  - Quadratic + interpolation: the per-expiry quadratic in implied variance, fit on the
    13 training expiries, then total implied variance w = sigma^2 T interpolated linearly in T
    at fixed forward moneyness k = m exp(-(r - q) T). This is the standard way to fill in a
    missing maturity from neighbouring smiles.

Scored on quotes where the market and all three models have an implied vol, per seed.
Writes results/holdout_expiries.json.

Usage (from the repo root, about 30 min on a laptop CPU):
    python -m scripts.holdout_expiries
"""
import argparse
import json

import numpy as np
import pandas as pd

from scripts.eval_iv_rmse import fit_quadratics, rmse_pts
from src.config import CSV_PATH, Q_DIV, R_RATE, RESULTS_DIR
from src.surface import market_iv, model_iv
from src.train import train_model

HOLDOUT_IDX = (2, 5, 8, 11, 14, 17)  # positions in the sorted list of 19 expiries; all interior
OUT_JSON = RESULTS_DIR / "holdout_expiries.json"


def interpolated_quadratic_iv(fits, df):
    """Implied vol at unseen expiries from the two neighbouring quadratic fits."""
    Ts = np.array(sorted(fits))
    out = np.full(len(df), np.nan)
    for i, (T, m) in enumerate(zip(df["T"].values, df["moneyness"].values)):
        j = np.searchsorted(Ts, T)
        if j == 0 or j == len(Ts):
            continue  # no neighbour on one side: would be extrapolation
        k = m * np.exp(-(R_RATE - Q_DIV) * T)
        w = []
        for Tn in (Ts[j - 1], Ts[j]):
            m_n = k * np.exp((R_RATE - Q_DIV) * Tn)
            w.append(max(np.polyval(fits[Tn][0], m_n), 1e-4) * Tn)
        a = (T - Ts[j - 1]) / (Ts[j] - Ts[j - 1])
        out[i] = np.sqrt(((1 - a) * w[0] + a * w[1]) / T)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=4000)
    args = ap.parse_args()

    df = pd.read_csv(CSV_PATH)
    df["market_iv"] = market_iv(df)
    expiries = np.sort(df["T"].round(6).unique())
    held = expiries[list(HOLDOUT_IDX)]
    is_held = df["T"].round(6).isin(held)
    df_train, df_test = df[~is_held], df[is_held]
    print(f"Held-out expiries (days): {np.round(held * 365.25).astype(int).tolist()}")
    print(f"Train: {len(df_train)} quotes on {len(expiries) - len(held)} expiries | test: {len(df_test)} quotes")

    iv_mkt = df_test["market_iv"].values
    iv_quad = interpolated_quadratic_iv(fit_quadratics(df_train), df_test)
    T_test = df_test["T"].round(6).values

    runs = []
    for seed in args.seeds:
        ivs = {"Quadratic + interpolation": iv_quad}
        for variant, name in (("baseline", "Baseline MLP"), ("pinn", "Penalized network")):
            model = train_model(variant, seed=seed, epochs=args.epochs, log_every=0, df=df, df_train=df_train)
            ivs[name] = model_iv(model, df_test)
        ok = np.isfinite(iv_mkt) & np.logical_and.reduce([np.isfinite(v) for v in ivs.values()])
        row = {"seed": seed, "n_scored": int(ok.sum()), "n_test": int(len(df_test))}
        for name, iv in ivs.items():
            row[name] = rmse_pts((iv - iv_mkt)[ok])
            row[f"{name} by expiry"] = {
                f"{T * 365.25:.0f}d": rmse_pts((iv - iv_mkt)[ok & (T_test == T)]) for T in held
            }
        runs.append(row)
        print(f"seed {seed}: " + "  ".join(f"{k} {row[k]:.2f}" for k in ivs) + f"  ({row['n_scored']}/{row['n_test']} scored)")

    names = list(ivs)
    summary = {
        name: {"mean": float(np.mean([r[name] for r in runs])), "std": float(np.std([r[name] for r in runs], ddof=1))
               if len(runs) > 1 else 0.0}
        for name in names
    }
    with open(OUT_JSON, "w") as fh:
        json.dump({"config": {"holdout_idx": list(HOLDOUT_IDX), "held_out_days": [round(T * 365.25) for T in held],
                              "epochs": args.epochs, "seeds": args.seeds},
                   "runs": runs, "summary": summary}, fh, indent=2)
    print("\nHeld-out-expiry IV RMSE, vol pts (mean ± std over seeds):")
    for name in names:
        print(f"  {name:<26} {summary[name]['mean']:.2f} ± {summary[name]['std']:.2f}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
