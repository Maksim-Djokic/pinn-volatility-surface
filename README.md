# PINN volatility surface

DRAFT: every number marked TBD has to come from a re-run on the original data snapshot.

A small neural network fitted to SPY option quotes. It maps (maturity T, moneyness m = K/S0) to a normalized call price c = C/S0. Training adds penalties for static arbitrage, so the fitted price surface is (approximately) free of butterfly, calendar and bull-spread arbitrage. Because the network is differentiable, Dupire's formula gives a local volatility surface from the same network with autograd.

## What it does

1. `src/data_loader.py` pulls the SPY option chain from yfinance and keeps liquid out-of-the-money quotes (details under Data).
2. `src/train.py` trains two networks with the same architecture on 80% of the quotes:
   - baseline: data loss only
   - PINN: data loss plus the four penalties below
3. `scripts/eval_iv_rmse.py` scores both on the other 20%, in implied volatility, next to a simple non-neural baseline (a quadratic in implied variance per expiry).
4. `scripts/seed_audit.py` repeats the comparison over 5 seeds and counts arbitrage violations on a 100x100 (T, m) grid.
5. `app.py` is a Streamlit app that shows the violation counts, the held-out errors and the local volatility surface.

## Why the penalties

A network fitted to prices only can return a surface that admits arbitrage between the quotes, which makes any Dupire local volatility computed from it meaningless (negative or undefined variance). In normalized variables the no-arbitrage conditions are inequalities on derivatives of c, enforced as squared hinge penalties on 2000 random (T, m) collocation points drawn fresh every epoch:

| Penalty | Condition | Default weight |
|---|---|---|
| butterfly | d2c/dm2 >= 0 | 10 |
| calendar | dc/dT + q c + (r - q) m dc/dm >= 0 | 2 |
| bull spread | -exp(-rT) <= dc/dm <= 0 | 1 |
| price bounds | c >= max(0, exp(-qT) - m exp(-rT)) | 1 |

Local volatility: sigma^2 = 2 (dc/dT + q c + (r - q) m dc/dm) / (m^2 d2c/dm2). The constraints are soft, so they reduce violations; they do not forbid them.

## Reproduce

Python 3.12. From a clean clone:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for development; `requirements.lock` lists everything installed in that environment. numpy 1.x does not work with the current Streamlit (pyarrow needs numpy 2).

Run everything from the repo root as modules:

```bash
python -m pytest                        # no market data needed
python -m scripts.sanity_test           # Dupire formula on an analytic Black-Scholes price
python -m src.train                     # needs data/options_cache/spy_cleaned.csv, writes models/*.pth
python -m scripts.eval_iv_rmse          # writes results/results.json
python -m scripts.seed_audit            # writes results/seed_audit.json, several minutes on CPU
streamlit run app.py
```

Data: `python -m src.data_loader` downloads a new live snapshot and overwrites the CSV. A new snapshot changes every number below. The snapshot used for the results is TBD (committed file or documented date, depending on what Yahoo's terms allow).

## Results

TBD after re-run. To be filled from `results/results.json` and `results/seed_audit.json`, nothing typed by hand.

Held-out implied-vol RMSE, vol points, 20% random split of the snapshot (single seed, 4000 epochs):

| Model | Test | ATM (abs(m-1) <= 5%) | Wings |
|---|---|---|---|
| Quadratic in implied variance, per expiry | TBD | TBD | TBD |
| MLP, data loss only | TBD | TBD | TBD |
| MLP + arbitrage penalties (PINN) | TBD | TBD | TBD |

Mean held-out IV RMSE over 5 seeds (1500 epochs, new random split and new initialization per seed):

| Model | Mean | Std |
|---|---|---|
| MLP, data loss only | TBD | TBD |
| MLP + arbitrage penalties (PINN) | TBD | TBD |

Violations on the 100x100 audit grid (seed audit means; shipped checkpoints): TBD.

The quadratic row is there on purpose. If it is more accurate than the networks, then the networks do not win on fit, and the argument for the PINN is the arbitrage-free surface and the usable local volatility, not lower error.

## Data

- Source: yfinance (Yahoo Finance), SPY option chain, all expiries with 0.02 <= T <= 1.5 years.
- Filters: 0.8 <= K/S0 <= 1.2, bid > 0, ask > bid, open interest >= 10, (ask - bid)/mid <= 25%.
- Price used: bid/ask mid. Calls with K >= S0 are used directly. Puts with K < S0 are converted to call prices with put-call parity.
- Rates: r = 4.3%, q = 1.2%, fixed constants in `src/train.py`. Source and date of these values: TBD.
- Snapshot date and number of quotes: TBD.

## Limitations

- SPY options are American style. Put-call parity and Dupire's formula assume European exercise, so the put conversion and the local volatility are approximations. Early-exercise value is not modeled.
- The test split is a random 20% of quotes inside the same strike and expiry range as the training quotes. It measures interpolation, not extrapolation to other strikes, expiries or days. A single snapshot is a single day.
- The constraints are soft penalties. Violations are counted on a grid, not ruled out.
- A model with many violation-free grid points can still violate at points between them.
- The input rescale in `OptionPricingPINN.forward` uses fixed constants chosen by hand.
- Rates and dividend yield are constants, not curves.
- The local volatility surface is only meaningful where the second strike derivative is positive and the network is not extrapolating; the app masks the rest.
- `scripts/sanity_test.py` checks the autograd Dupire formula on an analytic Black-Scholes price (constant 20% volatility is recovered). It does not test the trained network.
