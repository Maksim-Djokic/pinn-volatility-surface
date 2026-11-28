"""Detailed evaluation of the shipped seed-42 checkpoints against the per-expiry smiles.

All models are scored on the common mask (see scripts/scoring.py): the test quotes where the
market, the quadratic, SVI and every network in models/ (shipped and models/seeds/) have an
implied vol. Run it after run_seeds, so the mask is the one the seed study uses.

Reported, on the random 20% test split:
  - IV RMSE (vol pts) overall / ATM / wings / by maturity bucket, on the common mask
  - coverage (share of quotes with an implied vol) and price RMSE ($) over all quotes
  - paired bootstrap 95% CI for RMSE differences (resampling test quotes, not seeds)
  - butterfly and calendar violations of the two per-expiry smiles

Writes results/results.json and results/test_quote_ivs.csv (implied vol of every test quote
for the market and each model), both read by app.py.

Usage (from the repo root):
    python -m scripts.eval_iv_rmse
"""
import json

import numpy as np
import pandas as pd

from scripts.scoring import (common_mask, load_networks, network_prices, random_split_networks, rmse_pts, score,
                             smile_prices)
from src.bs_utils import implied_vol
from src.config import ATM_BAND, CSV_PATH, RESULTS_DIR
from src.smiles import fit_quadratics, fit_svi, smile_arbitrage, smile_iv
from src.surface import market_iv, split_quotes

N_BOOT = 2000
BUCKETS = [("T<=0.25", 0.0, 0.25), ("0.25<T<=0.75", 0.25, 0.75), ("T>0.75", 0.75, 1e9)]
SHOWN = {"Penalized network": "pinn_seed42", "Baseline MLP": "baseline_seed42", "Hard floor": "pinn_hard_seed42"}
OUT_PATH = RESULTS_DIR / "results.json"


def breakdown(df, err, mask) -> dict:
    m, T, e = df["moneyness"].values[mask], df["T"].values[mask], err[mask]
    atm = np.abs(m - 1.0) <= ATM_BAND
    return {
        "atm": rmse_pts(e[atm]), "wings": rmse_pts(e[~atm]),
        "by_maturity": {name: rmse_pts(e[(T > lo) & (T <= hi)]) for name, lo, hi in BUCKETS},
    }


def paired_bootstrap(err_a, err_b, n_boot=N_BOOT, seed=0):
    """95% CI of RMSE(a) - RMSE(b) in vol pts, resampling quotes."""
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(err_a), len(err_a))
        diffs[i] = rmse_pts(err_a[idx]) - rmse_pts(err_b[idx])
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def evaluate(df_eval: pd.DataFrame, networks: dict, smiles: dict):
    iv_mkt = market_iv(df_eval)
    prices = {k: network_prices(m, df_eval) for k, m in networks.items()}
    ivs = {k: implied_vol(c, df_eval["moneyness"].values, df_eval["T"].values) for k, c in prices.items()}
    for name, fits in smiles.items():
        ivs[name] = smile_iv(fits, df_eval)
        prices[name] = smile_prices(ivs[name], df_eval)
    return iv_mkt, ivs, prices, common_mask(iv_mkt, ivs)


def main():
    df = pd.read_csv(CSV_PATH)
    df_train, df_test = split_quotes(df)
    df_train = df_train.assign(market_iv=market_iv(df_train))
    smiles = {"Quadratic": fit_quadratics(df_train), "SVI": fit_svi(df_train)}
    paths = random_split_networks()
    networks = load_networks(paths)

    results = {"common_mask": {"networks": sorted(paths)}, "models": {}}
    for split, d in (("train", df_train), ("test", df_test)):
        iv_mkt, ivs, prices, mask = evaluate(d, networks, smiles)
        results["common_mask"][f"n_{split}"] = int(mask.sum())
        results["common_mask"][f"n_{split}_total"] = int(len(d))
        scores = score(ivs, prices, d, iv_mkt, mask)
        for label, key in (*SHOWN.items(), ("Quadratic", "Quadratic"), ("SVI", "SVI")):
            row = results["models"].setdefault(label, {})
            row[f"{split}_iv_rmse"] = scores[key]["iv_rmse"]
            row[f"{split}_coverage"] = scores[key]["coverage"]
            row[f"{split}_iv_rmse_own"] = scores[key]["iv_rmse_own"]
            row[f"{split}_price_rmse_usd"] = scores[key]["price_rmse_usd"]
            if split == "test":
                row.update(breakdown(d, ivs[key] - iv_mkt, mask))
        if split == "test":
            pd.DataFrame({"T": d["T"].values, "moneyness": d["moneyness"].values, "market": iv_mkt,
                          **{label: ivs[key] for label, key in (("SVI", "SVI"), ("Quadratic", "Quadratic"),
                                                                *SHOWN.items())}}
                         ).to_csv(RESULTS_DIR / "test_quote_ivs.csv", index=False, float_format="%.8g")
            e = {k: (ivs[k] - iv_mkt)[mask] for k in ("pinn_seed42", "baseline_seed42", "pinn_hard_seed42", "Quadratic", "SVI")}
            results["bootstrap"] = {
                "PINN_minus_Baseline": paired_bootstrap(e["pinn_seed42"], e["baseline_seed42"]),
                "PINN_minus_Quadratic": paired_bootstrap(e["pinn_seed42"], e["Quadratic"]),
                "Hard_minus_SVI": paired_bootstrap(e["pinn_hard_seed42"], e["SVI"]),
                "Hard_minus_Quadratic": paired_bootstrap(e["pinn_hard_seed42"], e["Quadratic"]),
                "note": "95% CI over resampled common-mask test quotes, vol pts. One training seed.",
            }
    results["smile_arbitrage"] = {k: smile_arbitrage(v) for k, v in smiles.items()}

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    cm = results["common_mask"]
    print(f"Common mask: {cm['n_test']}/{cm['n_test_total']} test quotes, {cm['n_train']}/{cm['n_train_total']} "
          f"train quotes, over {len(cm['networks'])} networks + 2 smiles")
    print(f"\n{'model':<20}{'train':>7}{'test':>7}{'ATM':>7}{'wings':>7}{'cover%':>8}{'price $':>9}   [IV in vol pts]")
    for name, r in results["models"].items():
        print(f"{name:<20}{r['train_iv_rmse']:>7.2f}{r['test_iv_rmse']:>7.2f}{r['atm']:>7.2f}{r['wings']:>7.2f}"
              f"{r['test_coverage']:>8.1f}{r['test_price_rmse_usd']:>9.3f}")
    b = results["bootstrap"]
    print(f"\nBootstrap 95% CI (vol pts): PINN-Baseline {np.round(b['PINN_minus_Baseline'], 2)}, "
          f"PINN-Quadratic {np.round(b['PINN_minus_Quadratic'], 2)}, Hard-SVI {np.round(b['Hard_minus_SVI'], 2)}, "
          f"Hard-Quadratic {np.round(b['Hard_minus_Quadratic'], 2)}")
    for k, v in results["smile_arbitrage"].items():
        print(f"{k} static arbitrage: butterfly {v['butterfly_viol_pct']:.2f}%, calendar {v['calendar_viol_pct']:.2f}%")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
