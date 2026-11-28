"""Multi-seed study: train every (variant, seed) once, then score all of them the same way.

1. Training: each missing checkpoint models/seeds/{variant}_seed{seed}.pth is trained on the
   fixed 80% split (seed 42) and saved. Existing checkpoints are reused (--retrain to redo).
2. Scoring, for every checkpoint of the requested variants:
     - test IV RMSE (vol pts) on the common mask: test quotes where the market, both smiles and
       every random-split network in models/ have an implied vol (scripts/scoring.py)
     - coverage and price RMSE ($ per share) over all test quotes
     - static-arbitrage violation rates on a 100 x 100 grid over the quoted (T, m) box, and on
       an extended box (m in [0.6, 1.5]) to probe extrapolation
   Mean and std are over seeds. Seeds vary initialization and collocation sampling only; the
   split is fixed, so split-to-split variance is not captured.

Writes results/seed_results.json (+ .csv).

Examples (from the repo root):
    python -m scripts.run_seeds                                      # baseline + pinn, seeds 0-4
    python -m scripts.run_seeds --variants baseline pinn pinn_wide pinn_vega pinn_hard
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from scripts.eval_iv_rmse import evaluate
from scripts.scoring import load_networks, random_split_networks, score
from src.config import (CSV_PATH, EPOCHS, GRID_N, LR, MODEL_DIR, N_COLLOCATION, RESULTS_DIR, SPLIT_SEED, TOL,
                        WIDE_M_RANGE)
from src.smiles import fit_quadratics, fit_svi
from src.surface import market_iv, split_quotes, violation_rates
from src.train import make_config, save_model, train_model

OUT_JSON = RESULTS_DIR / "seed_results.json"
OUT_CSV = RESULTS_DIR / "seed_results.csv"
SEED_MODEL_DIR = MODEL_DIR / "seeds"


def summarize(runs: list[dict]) -> dict:
    summary = {}
    for variant in dict.fromkeys(r["variant"] for r in runs):
        rs = [r for r in runs if r["variant"] == variant]
        s = {"n_seeds": len(rs)}
        for k in (k for k in rs[0] if k not in ("variant", "seed", "train_seconds")):
            vals = np.array([r[k] for r in rs], dtype=float)
            s[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        summary[variant] = s
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["baseline", "pinn"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--vega-floor", type=float, default=0.05)
    ap.add_argument("--retrain", action="store_true", help="retrain even if the checkpoint exists")
    args = ap.parse_args()

    df = pd.read_csv(CSV_PATH)
    train_seconds = {}
    for variant in args.variants:
        for seed in args.seeds:
            path = SEED_MODEL_DIR / f"{variant}_seed{seed}.pth"
            if path.exists() and not args.retrain:
                continue
            t0 = time.time()
            model = train_model(variant, seed=seed, split_seed=SPLIT_SEED, epochs=args.epochs,
                                vega_floor=args.vega_floor, log_every=0, df=df)
            train_seconds[(variant, seed)] = round(time.time() - t0, 1)
            save_model(model, path, make_config(variant, seed, SPLIT_SEED, args.epochs, LR, N_COLLOCATION,
                                                args.vega_floor))
            print(f"trained {variant} seed {seed} ({train_seconds[(variant, seed)]:.0f}s)", flush=True)

    df_train, df_test = split_quotes(df)
    df_train = df_train.assign(market_iv=market_iv(df_train))
    smiles = {"Quadratic": fit_quadratics(df_train), "SVI": fit_svi(df_train)}
    paths = random_split_networks()
    networks = load_networks(paths)
    iv_mkt, ivs, prices, mask = evaluate(df_test, networks, smiles)
    scores = score(ivs, prices, df_test, iv_mkt, mask)
    T_lo, T_hi = float(df["T"].min()), float(df["T"].max())
    m_lo, m_hi = float(df["moneyness"].min()), float(df["moneyness"].max())

    runs = []
    for variant in args.variants:
        for seed in args.seeds:
            key = f"{variant}_seed{seed}"
            row = {"variant": variant, "seed": seed}
            row.update({f"test_{k}": v for k, v in scores[key].items()})
            row.update({f"viol_{k}": v for k, v in violation_rates(networks[key], T_lo, T_hi, m_lo, m_hi).items()})
            row.update({f"ext_viol_{k}": v
                        for k, v in violation_rates(networks[key], T_lo, T_hi, *WIDE_M_RANGE).items()})
            runs.append(row)

    out = {
        "config": {"split_seed": SPLIT_SEED, "epochs": args.epochs, "grid_n": GRID_N, "tol": TOL,
                   "extended_m_range": list(WIDE_M_RANGE), "n_test_common": int(mask.sum()),
                   "n_test_total": int(len(df_test)), "networks_in_mask": sorted(paths)},
        "runs": runs,
        "summary": summarize(runs),
        "smiles": {k: scores[k] for k in smiles},
    }
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    pd.DataFrame(runs).to_csv(OUT_CSV, index=False)

    cols = [("test_iv_rmse", "IV rmse"), ("test_coverage", "cover%"), ("test_price_rmse_usd", "price $"),
            ("viol_butterfly", "fly%"), ("viol_calendar", "cal%"), ("viol_price_bound", "bound%"),
            ("ext_viol_butterfly", "ext fly%")]
    print(f"\nCommon mask: {mask.sum()}/{len(df_test)} test quotes. Mean ± std over seeds:")
    print(f"{'variant':<12}{'n':>3}" + "".join(f"{lab:>15}" for _, lab in cols))
    for v, s in out["summary"].items():
        print(f"{v:<12}{s['n_seeds']:>3}" + "".join(f"{s[k]['mean']:>8.2f}±{s[k]['std']:<6.2f}" for k, _ in cols))
    for k, v in out["smiles"].items():
        print(f"{k:<15} IV rmse {v['iv_rmse']:.2f}  price ${v['price_rmse_usd']:.3f}")
    print(f"Wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
