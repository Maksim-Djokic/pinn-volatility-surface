"""Held-out-expiry test: can each model price a maturity it has never seen?

The random 80/20 split only tests interpolation between quotes of the same expiries, where a
per-expiry smile wins easily. Here six whole expiries (every third interior one) are removed
from training, and every model is scored on them:

  - networks (baseline MLP, penalized, hard floor), trained on the other 13 expiries
  - quadratic and SVI smiles fit on the 13 training expiries, with total implied variance
    interpolated linearly in T at fixed forward moneyness between the two neighbouring fits,
    the standard way to fill in a missing maturity

IV RMSE is on one common mask: held-out quotes where the market and every model (all variants,
all seeds) have an implied vol. Coverage and price RMSE ($) cover all held-out quotes.
Checkpoints go to models/holdout/ and are reused on a re-run (--retrain to redo).
Writes results/holdout_expiries.json.

Usage (from the repo root, about an hour on a laptop CPU the first time):
    python -m scripts.holdout_expiries
"""
import argparse
import json

import numpy as np
import pandas as pd

from scripts.scoring import common_mask, network_prices, score, smile_prices
from src.bs_utils import implied_vol
from src.config import CSV_PATH, EPOCHS, LR, MODEL_DIR, N_COLLOCATION, RESULTS_DIR, SPLIT_SEED
from src.smiles import fit_quadratics, fit_svi, interpolated_iv
from src.surface import load_model, market_iv
from src.train import make_config, save_model, train_model

HOLDOUT_IDX = (2, 5, 8, 11, 14, 17)  # positions in the sorted list of 19 expiries; all interior
OUT_JSON = RESULTS_DIR / "holdout_expiries.json"
CKPT_DIR = MODEL_DIR / "holdout"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["baseline", "pinn", "pinn_hard"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(CSV_PATH)
    df["market_iv"] = market_iv(df)
    expiries = np.sort(df["T"].round(6).unique())
    held = expiries[list(HOLDOUT_IDX)]
    is_held = df["T"].round(6).isin(held)
    df_train, df_test = df[~is_held], df[is_held]
    print(f"Held-out expiries (days): {np.round(held * 365.25).astype(int).tolist()}")
    print(f"Train: {len(df_train)} quotes on {len(expiries) - len(held)} expiries | test: {len(df_test)} quotes")

    ivs, prices = {}, {}
    for name, fits in (("Quadratic", fit_quadratics(df_train)), ("SVI", fit_svi(df_train))):
        ivs[name] = interpolated_iv(fits, df_test)
        prices[name] = smile_prices(ivs[name], df_test)
    for variant in args.variants:
        for seed in args.seeds:
            path = CKPT_DIR / f"{variant}_seed{seed}.pth"
            if args.retrain or not path.exists():
                model = train_model(variant, seed=seed, epochs=args.epochs, log_every=0, df=df, df_train=df_train)
                save_model(model, path, make_config(variant, seed, SPLIT_SEED, args.epochs, LR, N_COLLOCATION, 0.05)
                           | {"trained_on": "all quotes except held-out expiries " + str(list(HOLDOUT_IDX))})
                print(f"trained {variant} seed {seed}", flush=True)
            key = f"{variant}_seed{seed}"
            prices[key] = network_prices(load_model(path), df_test)
            ivs[key] = implied_vol(prices[key], df_test["moneyness"].values, df_test["T"].values)

    iv_mkt = df_test["market_iv"].values
    mask = common_mask(iv_mkt, ivs)
    scores = score(ivs, prices, df_test, iv_mkt, mask)
    T_test = df_test["T"].round(6).values
    by_expiry = {k: {f"{T * 365.25:.0f}d": float(np.sqrt(np.mean(((ivs[k] - iv_mkt) ** 2)[mask & (T_test == T)])) * 100)
                     for T in held} for k in ivs}

    summary = {name: scores[name] for name in ("Quadratic", "SVI")}
    for variant in args.variants:
        rows = [scores[f"{variant}_seed{s}"] for s in args.seeds]
        summary[variant] = {k: {"mean": float(np.mean([r[k] for r in rows])),
                                "std": float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0}
                            for k in rows[0]}
    OUT_JSON.write_text(json.dumps({
        "config": {"holdout_idx": list(HOLDOUT_IDX), "held_out_days": [round(T * 365.25) for T in held],
                   "epochs": args.epochs, "seeds": args.seeds, "n_test_common": int(mask.sum()),
                   "n_test_total": int(len(df_test))},
        "summary": summary, "per_model": scores, "by_expiry": by_expiry,
    }, indent=2))

    print(f"\nCommon mask: {mask.sum()}/{len(df_test)} held-out quotes. IV RMSE (vol pts), coverage, price RMSE:")
    for name, s in summary.items():
        if isinstance(s["iv_rmse"], dict):
            print(f"  {name:<12} {s['iv_rmse']['mean']:.2f} ± {s['iv_rmse']['std']:.2f}  "
                  f"cover {s['coverage']['mean']:.0f}%  ${s['price_rmse_usd']['mean']:.3f}")
        else:
            print(f"  {name:<12} {s['iv_rmse']:.2f}  cover {s['coverage']:.0f}%  ${s['price_rmse_usd']:.3f}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
