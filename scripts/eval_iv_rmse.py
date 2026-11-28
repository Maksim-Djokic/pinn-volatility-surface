"""Offline evaluation: held-out implied-vol RMSE for the PINN, the baseline MLP and a
per-expiry quadratic baseline, all scored on the same quotes.

Writes results/results.json, which app.py reads. Keys this script does not produce
(for example "five_seed_mean_test_iv_rmse") are preserved.

Reported:
  - IV RMSE (vol pts) on train and test, overall / ATM / wings / by maturity bucket
  - how many quotes were excluded and why (no implied vol for the market or a model)
  - paired bootstrap 95% CI for the RMSE differences (resampling test quotes, NOT seeds)
  - butterfly and calendar violations of the per-expiry quadratic baseline

Usage (from the repo root):
    python scripts/eval_iv_rmse.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from src.pinn_model import OptionPricingPINN  # noqa: E402

R, Q = 0.043, 0.012
SPLIT_FRAC, SPLIT_SEED = 0.80, 42  # must match training and app.py
ATM_BAND = 0.05                    # |m - 1| <= 5% counts as "ATM"
N_BOOT = 2000
TOL = 1e-6

BUCKETS = [("T<=0.25", 0.0, 0.25), ("0.25<T<=0.75", 0.25, 0.75), ("T>0.75", 0.75, 1e9)]

CSV_PATH = os.path.join(ROOT, "data", "options_cache", "spy_cleaned.csv")
MODEL_PATHS = {
    "PINN": os.path.join(ROOT, "models", "pinn_spy_surface.pth"),
    "Baseline": os.path.join(ROOT, "models", "baseline_spy_surface.pth"),
}
OUT_PATH = os.path.join(ROOT, "results", "results.json")


def bs_call_norm(iv, m, T):
    """Normalized BS call c = C/S0 with strike m = K/S0 (vectorized)."""
    sq = iv * np.sqrt(T)
    d1 = (-np.log(m) + (R - Q + 0.5 * iv ** 2) * T) / sq
    d2 = d1 - sq
    return np.exp(-Q * T) * norm.cdf(d1) - m * np.exp(-R * T) * norm.cdf(d2)


def implied_vol(c_norm, m, T):
    """Black-Scholes implied vol (decimal) from a normalized call price; NaN if undefined."""
    intrinsic = max(0.0, np.exp(-Q * T) - m * np.exp(-R * T))
    if not np.isfinite(c_norm) or c_norm <= intrinsic or c_norm <= 0:
        return np.nan
    try:
        return brentq(lambda v: bs_call_norm(v, m, T) - c_norm, 1e-4, 3.0)
    except (ValueError, RuntimeError):
        return np.nan


def load_model(path):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model = OptionPricingPINN()
    model.load_state_dict(state)
    model.eval()
    return model


def model_iv(model, df):
    x = torch.tensor(df[["T", "moneyness"]].values, dtype=torch.float32)
    with torch.no_grad():
        c = model(x).numpy().ravel()
    return np.array([implied_vol(ci, mi, Ti) for ci, mi, Ti in zip(c, df["moneyness"], df["T"])])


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


def rmse_pts(err):
    return float(np.sqrt(np.mean(err ** 2)) * 100.0) if len(err) else float("nan")


def summarize(df, iv_pred, mask):
    err = (iv_pred - df["market_iv"].values)[mask]
    m = df["moneyness"].values[mask]
    T = df["T"].values[mask]
    atm = np.abs(m - 1.0) <= ATM_BAND
    return {
        "n": int(mask.sum()),
        "rmse": rmse_pts(err),
        "atm": rmse_pts(err[atm]),
        "wings": rmse_pts(err[~atm]),
        "by_maturity": {name: rmse_pts(err[(T > lo) & (T <= hi)]) for name, lo, hi in BUCKETS},
    }


def paired_bootstrap(err_a, err_b, n_boot=N_BOOT, seed=0):
    """95% CI of RMSE(a) - RMSE(b) in vol pts, resampling quotes."""
    rng = np.random.default_rng(seed)
    n = len(err_a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = rmse_pts(err_a[idx]) - rmse_pts(err_b[idx])
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def main():
    df = pd.read_csv(CSV_PATH)
    # Split the FULL dataset first, exactly as the app does, then invert IVs.
    df_train = df.sample(frac=SPLIT_FRAC, random_state=SPLIT_SEED)
    df_test = df.drop(df_train.index)
    splits = (("train", df_train), ("test", df_test))

    for _, d in splits:
        d["market_iv"] = [implied_vol(c, m, T) for c, m, T in zip(d["normalized_price"], d["moneyness"], d["T"])]

    models = {k: load_model(v) for k, v in MODEL_PATHS.items()}
    fits = fit_quadratics(df_train)
    ivs = {}
    for split, d in splits:
        ivs[split] = {k: model_iv(m, d) for k, m in models.items()}
        ivs[split]["Quadratic"] = quadratic_iv(fits, d)

    results = {"shipped": {}, "quadratic": {}, "meta": {"excluded": {}}, "bootstrap": {}}
    masks = {}
    for split, d in splits:
        fin = {k: np.isfinite(v) for k, v in ivs[split].items()}
        fin["market"] = np.isfinite(d["market_iv"].values)
        mask = np.logical_and.reduce(list(fin.values()))
        masks[split] = mask
        results["meta"][f"n_{split}_total"] = int(len(d))
        results["meta"][f"n_{split}_common"] = int(mask.sum())
        results["meta"]["excluded"][split] = {f"{k}_undefined": int((~v).sum()) for k, v in fin.items()}

    for k in ("PINN", "Baseline"):
        tr = summarize(df_train, ivs["train"][k], masks["train"])
        te = summarize(df_test, ivs["test"][k], masks["test"])
        results["shipped"][k] = {
            "train": tr["rmse"], "test": te["rmse"], "test_atm": te["atm"], "test_wings": te["wings"],
            "by_maturity": te["by_maturity"], "n_train": tr["n"], "n_test": te["n"],
        }
    tr = summarize(df_train, ivs["train"]["Quadratic"], masks["train"])
    te = summarize(df_test, ivs["test"]["Quadratic"], masks["test"])
    results["quadratic"] = {
        "train": tr["rmse"], "test": te["rmse"], "test_atm": te["atm"], "test_wings": te["wings"],
        "by_maturity": te["by_maturity"], "n_train": tr["n"], "n_test": te["n"],
    }
    results["quadratic"].update(quadratic_arbitrage(fits))

    mt = masks["test"]
    mkt = df_test["market_iv"].values
    e = {k: (ivs["test"][k] - mkt)[mt] for k in ("PINN", "Baseline", "Quadratic")}
    results["bootstrap"] = {
        "PINN_minus_Baseline": paired_bootstrap(e["PINN"], e["Baseline"]),
        "PINN_minus_Quadratic": paired_bootstrap(e["PINN"], e["Quadratic"]),
        "note": "95% CI over resampled test quotes, vol pts. Does not capture training-seed variance.",
    }

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    merged = {}
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH) as fh:
            merged = json.load(fh)
    merged.update(results)
    with open(OUT_PATH, "w") as fh:
        json.dump(merged, fh, indent=2)

    meta = results["meta"]
    print(f"Scored quotes (IV defined for market and all three models): "
          f"{meta['n_train_common']}/{meta['n_train_total']} train, {meta['n_test_common']}/{meta['n_test_total']} test")
    print("Quotes without an IV (overlapping counts):")
    for split in ("train", "test"):
        print(f"  {split}: {meta['excluded'][split]}")
    print(f"\n{'model':<12}{'train':>8}{'test':>8}{'ATM':>8}{'wings':>8}   by maturity (test)   [vol pts]")
    for name, d in (("PINN", results["shipped"]["PINN"]), ("Baseline", results["shipped"]["Baseline"]),
                    ("Quadratic", results["quadratic"])):
        bm = "  ".join(f"{b}:{v:.2f}" for b, v in d["by_maturity"].items())
        print(f"{name:<12}{d['train']:>8.2f}{d['test']:>8.2f}{d['test_atm']:>8.2f}{d['test_wings']:>8.2f}   {bm}")
    b = results["bootstrap"]
    print(f"\nBootstrap 95% CI (vol pts): PINN-Baseline {b['PINN_minus_Baseline']}, "
          f"PINN-Quadratic {b['PINN_minus_Quadratic']}")
    qa = results["quadratic"]
    print(f"Quadratic baseline static arbitrage: butterfly {qa['butterfly_viol_pct']:.2f}% of nodes, "
          f"calendar {qa['calendar_viol_pct']:.2f}% of nodes ({qa['n_expiries']} expiries)")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()