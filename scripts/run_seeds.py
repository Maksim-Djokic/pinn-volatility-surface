"""Multi-seed training and evaluation, one pipeline for every variant.

For each (variant, seed): train, then measure
  - train and test implied-vol RMSE (vol pts), plus test ATM / wings / maturity buckets
  - the share of quotes scored (model and market both have an implied vol)
  - static-arbitrage violation rates on a 100 x 100 grid over the quoted (T, m) box
  - the same rates on an extended box (m in [0.6, 1.5]) to probe extrapolation
and write results/seed_results.json (+ .csv). Mean and std are over seeds.

The train/test split is FIXED (seed 42) so every model is scored on the same test quotes
as the app. Seeds therefore capture initialization and collocation-sampling noise only,
not split-to-split variance.

Examples (from the repo root):
    python scripts/run_seeds.py                          # baseline + pinn, seeds 0-4
    python scripts/run_seeds.py --variants baseline pinn pinn_wide pinn_vega --seeds 0 1 2 3 4
    python scripts/run_seeds.py --resume                 # skip (variant, seed) pairs already done
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
from bs_utils import R_RATE, Q_DIV, implied_vol  # noqa: E402
from train import SPLIT_FRAC, SPLIT_SEED, WIDE_M_RANGE, make_config, save_model, train_model  # noqa: E402

CSV_PATH = os.path.join(ROOT, "data", "options_cache", "spy_cleaned.csv")
OUT_JSON = os.path.join(ROOT, "results", "seed_results.json")
OUT_CSV = os.path.join(ROOT, "results", "seed_results.csv")
SEED_MODEL_DIR = os.path.join(ROOT, "models", "seeds")
TOL = 1e-6
ATM_BAND = 0.05
GRID_N = 100
BUCKETS = [("T<=0.25", 0.0, 0.25), ("0.25<T<=0.75", 0.25, 0.75), ("T>0.75", 0.75, 1e9)]


def derivatives(model, T_np, m_np):
    with torch.enable_grad():
        x = torch.tensor(np.column_stack([T_np.ravel(), m_np.ravel()]), dtype=torch.float32, requires_grad=True)
        c = model(x)
        g = torch.autograd.grad(c, x, grad_outputs=torch.ones_like(c), create_graph=True)[0]
        c_T, c_m = g[:, 0:1], g[:, 1:2]
        c_mm = torch.autograd.grad(c_m, x, grad_outputs=torch.ones_like(c_m))[0][:, 1:2]
    f = lambda t: t.detach().numpy().ravel()
    return f(c), f(c_T), f(c_m), f(c_mm)


def violation_rates(model, T_lo, T_hi, m_lo, m_hi, n=GRID_N):
    """Percent of grid nodes whose constraint residual is below -TOL (same definitions as app.py)."""
    T_mesh, m_mesh = np.meshgrid(np.linspace(T_lo, T_hi, n), np.linspace(m_lo, m_hi, n))
    T, m = T_mesh.ravel(), m_mesh.ravel()
    c, c_T, c_m, c_mm = derivatives(model, T, m)
    lower = np.maximum(0.0, np.exp(-Q_DIV * T) - m * np.exp(-R_RATE * T))
    res = {
        "butterfly": c_mm,
        "calendar": c_T + Q_DIV * c + (R_RATE - Q_DIV) * m * c_m,
        "bull_upper": -c_m,
        "bull_lower": c_m + np.exp(-R_RATE * T),
        "price_bound": c - lower,
    }
    return {k: float((v < -TOL).mean() * 100.0) for k, v in res.items()}


def rmse_pts(err):
    return float(np.sqrt(np.mean(err ** 2)) * 100.0) if len(err) else float("nan")


def model_iv(model, d):
    x = torch.tensor(d[["T", "moneyness"]].values, dtype=torch.float32)
    with torch.no_grad():
        c = model(x).numpy().ravel()
    return np.array([implied_vol(ci, mi, Ti) for ci, mi, Ti in zip(c, d["moneyness"], d["T"])])


def evaluate(model, df_train, df_test, iv_mkt_train, iv_mkt_test, T_lo, T_hi, m_lo, m_hi):
    out = {}
    for split, d, iv_m in (("train", df_train, iv_mkt_train), ("test", df_test, iv_mkt_test)):
        iv_p = model_iv(model, d)
        ok = np.isfinite(iv_p) & np.isfinite(iv_m)
        err = (iv_p - iv_m)[ok]
        out[f"{split}_iv_rmse"] = rmse_pts(err)
        out[f"{split}_coverage"] = float(ok.mean() * 100.0)
        if split == "test":
            m = d["moneyness"].values[ok]
            T = d["T"].values[ok]
            atm = np.abs(m - 1.0) <= ATM_BAND
            out["test_iv_rmse_atm"] = rmse_pts(err[atm])
            out["test_iv_rmse_wings"] = rmse_pts(err[~atm])
            for name, lo, hi in BUCKETS:
                out[f"test_iv_rmse_{name}"] = rmse_pts(err[(T > lo) & (T <= hi)])
    for k, v in violation_rates(model, T_lo, T_hi, m_lo, m_hi).items():
        out[f"viol_{k}"] = v
    for k, v in violation_rates(model, T_lo, T_hi, WIDE_M_RANGE[0], WIDE_M_RANGE[1]).items():
        out[f"ext_viol_{k}"] = v
    return out


def summarize(runs):
    summary = {}
    for variant in sorted({r["variant"] for r in runs}):
        rs = [r for r in runs if r["variant"] == variant]
        keys = [k for k in rs[0] if k not in ("variant", "seed", "train_seconds")]
        s = {"n_seeds": len(rs)}
        for k in keys:
            vals = np.array([r[k] for r in rs], dtype=float)
            s[k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
        summary[variant] = s
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["baseline", "pinn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=4000)
    ap.add_argument("--vega-floor", type=float, default=0.05)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-save-models", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(CSV_PATH)
    df_train = df.sample(frac=SPLIT_FRAC, random_state=SPLIT_SEED)
    df_test = df.drop(df_train.index)
    iv_mkt_train = np.array([implied_vol(c, m, T) for c, m, T in
                             zip(df_train["normalized_price"], df_train["moneyness"], df_train["T"])])
    iv_mkt_test = np.array([implied_vol(c, m, T) for c, m, T in
                            zip(df_test["normalized_price"], df_test["moneyness"], df_test["T"])])
    T_lo, T_hi = float(df["T"].min()), float(df["T"].max())
    m_lo, m_hi = float(df["moneyness"].min()), float(df["moneyness"].max())

    runs = []
    if args.resume and os.path.exists(OUT_JSON):
        with open(OUT_JSON) as fh:
            runs = json.load(fh).get("runs", [])
    done = {(r["variant"], r["seed"]) for r in runs}

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    for variant in args.variants:
        for seed in args.seeds:
            if (variant, seed) in done:
                print(f"skip {variant} seed {seed} (already done)")
                continue
            t0 = time.time()
            model = train_model(variant, seed=seed, split_seed=SPLIT_SEED, epochs=args.epochs,
                                vega_floor=args.vega_floor, log_every=0, df=df)
            row = {"variant": variant, "seed": seed, "train_seconds": round(time.time() - t0, 1)}
            row.update(evaluate(model, df_train, df_test, iv_mkt_train, iv_mkt_test, T_lo, T_hi, m_lo, m_hi))
            runs.append(row)
            if not args.no_save_models:
                cfg = make_config(variant, seed, SPLIT_SEED, args.epochs, 3e-3, 2000, args.vega_floor)
                save_model(model, os.path.join(SEED_MODEL_DIR, f"{variant}_seed{seed}.pth"), cfg)
            with open(OUT_JSON, "w") as fh:  # written after every run so a crash loses nothing
                json.dump({"config": {"split_seed": SPLIT_SEED, "epochs": args.epochs, "grid_n": GRID_N,
                                      "tol": TOL, "extended_m_range": list(WIDE_M_RANGE)},
                           "runs": runs, "summary": summarize(runs)}, fh, indent=2)
            print(f"{variant:<16} seed {seed}  test IV RMSE {row['test_iv_rmse']:.2f}  "
                  f"butterfly {row['viol_butterfly']:.2f}%  calendar {row['viol_calendar']:.2f}%  "
                  f"ext price-bound {row['ext_viol_price_bound']:.1f}%  ({row['train_seconds']:.0f}s)")

    pd.DataFrame(runs).to_csv(OUT_CSV, index=False)
    summary = summarize(runs)
    cols = [("test_iv_rmse", "test IV"), ("test_coverage", "scored%"), ("viol_butterfly", "fly%"),
            ("viol_calendar", "cal%"), ("viol_bull_upper", "bullU%"), ("viol_bull_lower", "bullL%"),
            ("viol_price_bound", "bound%"), ("ext_viol_price_bound", "extbound%")]
    print("\nMean ± std over seeds (vol pts / % of grid):")
    print(f"{'variant':<16}{'n':>3}" + "".join(f"{lab:>16}" for _, lab in cols))
    for v, s in summary.items():
        print(f"{v:<16}{s['n_seeds']:>3}" + "".join(f"{s[k]['mean']:>9.2f}±{s[k]['std']:<5.2f}" for k, _ in cols))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()