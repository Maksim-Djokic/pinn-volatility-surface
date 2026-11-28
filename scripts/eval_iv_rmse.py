"""Offline evaluation: held-out implied-vol RMSE for the PINN, the baseline MLP and a
per-expiry quadratic baseline, all scored on the same quotes.

Writes results/results.json, which app.py reads.

Reported:
  - IV RMSE (vol pts) on train and test, overall / ATM / wings / by maturity bucket
  - how many quotes were excluded and why (no implied vol for the market or a model)
  - paired bootstrap 95% CI for the RMSE differences (resampling test quotes, NOT seeds)
  - butterfly and calendar violations of the per-expiry quadratic baseline

Usage (from the repo root):
    python -m scripts.eval_iv_rmse
"""
import json

import numpy as np
import pandas as pd

from src.config import ATM_BAND, CSV_PATH, MODEL_DIR, RESULTS_DIR
from src.smiles import fit_quadratics, smile_arbitrage as quadratic_arbitrage, smile_iv as quadratic_iv
from src.surface import load_model, market_iv, model_iv, split_quotes

N_BOOT = 2000
BUCKETS = [("T<=0.25", 0.0, 0.25), ("0.25<T<=0.75", 0.25, 0.75), ("T>0.75", 0.75, 1e9)]
MODEL_PATHS = {"PINN": MODEL_DIR / "pinn_spy_surface.pth", "Baseline": MODEL_DIR / "baseline_spy_surface.pth"}
OUT_PATH = RESULTS_DIR / "results.json"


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
    df_train, df_test = split_quotes(df)
    splits = (("train", df_train), ("test", df_test))

    for _, d in splits:
        d["market_iv"] = market_iv(d)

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

    OUT_PATH.parent.mkdir(exist_ok=True)
    with open(OUT_PATH, "w") as fh:
        json.dump(results, fh, indent=2)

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