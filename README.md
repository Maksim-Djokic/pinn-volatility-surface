# SPY volatility surface with static-arbitrage penalties

A small neural network fitted to one day of SPY option quotes. Training adds penalties for butterfly, calendar and bull-spread arbitrage, and the Dupire local volatility surface is read off the network's derivatives with autograd. Every result is compared with the same network trained without penalties and with a per-expiry quadratic fit, which is the simple thing a practitioner would try first.

![Dupire local volatility of the penalized network and the unpenalized baseline](docs/local_vol.png)

*Local volatility from the two shipped checkpoints (seed 42). Without the penalties, the fitted price curve is concave in strike below m ≈ 0.92 at every maturity. That is a negative risk-neutral density, so Dupire's formula has no solution there.*

## Results

All numbers below come from `results/*.json`, produced by the scripts in `scripts/` on the committed data snapshot. Means and standard deviations are over 5 training seeds (0 to 4) on one fixed 80/20 split, so they capture initialization noise, not split-to-split noise.

**Static arbitrage, % of a 100 × 100 grid over the quoted (T, m) range**

| Condition | Baseline MLP | Penalized network |
|---|---|---|
| Butterfly, ∂²c/∂m² ≥ 0 | 29.97 ± 17.50 | **0.25 ± 0.09** |
| Calendar | 1.2 ± 2.3 | 1.1 ± 2.5 |
| Bull spread, ∂c/∂m ≤ 0 | 2.8 ± 1.8 | 3.1 ± 1.9 |
| Bull spread, ∂c/∂m ≥ −e^(−rT) | 0.2 ± 0.4 | 0.3 ± 0.6 |
| Price lower bound | 10.1 ± 2.8 | 8.4 ± 1.0 |
| Butterfly, strikes extended to m 0.6 to 1.5 | 34.6 ± 13.3 | 2.3 ± 1.9 |
| Price lower bound, m 0.6 to 1.5 | 29.7 ± 5.6 | 12.6 ± 8.4 |

**Fit, implied-vol RMSE in vol points (1 = 1% of implied vol)**

| Model | Random 20% of quotes | Six held-out expiries |
|---|---|---|
| Per-expiry quadratic in implied variance | **0.43** | **0.43 ± 0.01** (with interpolation in T) |
| Baseline MLP | 2.50 ± 0.39 | 2.17 ± 0.28 |
| Penalized network | 2.76 ± 0.52 | 2.36 ± 0.35 |

What this says:

- The penalties do their job where the data is. Negative density drops from about 30% of the grid to 0.25%, and the local volatility surface becomes defined everywhere in the quoted range.
- They do not make the network more accurate. The difference between the two networks is smaller than the seed-to-seed spread.
- A quadratic per expiry is five to six times more accurate than either network. That holds even on six whole expiries the models never saw, where the quadratic fills each gap by interpolating total variance between neighbouring expiries. So the case for the network is a single smooth, nearly arbitrage-free surface with usable derivatives, not fit.
- Train and test errors are about equal (2.44 vs 2.50 for the baseline, 2.67 vs 2.76 penalized), so the networks underfit the smile rather than overfitting the quotes.
- The penalties only act where collocation points land. Outside the quoted strikes violations return. The price lower bound still fails on 8% of the quoted grid; in the shipped checkpoint every such node is at a maturity under 0.21 years.

Two variants are also in `results/seed_results.json`. Spreading collocation points over m 0.6 to 1.5 (`pinn_wide`) changes little. Weighting the price loss by 1/vega² (`pinn_vega`) roughly approximates an implied-vol loss: it scores more quotes (95%) but its error rises to 4.55 ± 1.48.

The app's checkpoints (seed 42) happen to score better than these means: 1.62 (penalized) and 1.96 (baseline) on the 374 test quotes that every model can price, against 0.43 for the quadratic. Retraining seed 42 from this code reproduces them exactly. Quote the multi-seed numbers, not these.

## Method

- **Model.** MLP with 4 hidden layers of 64 units and Softplus activations, so second derivatives exist everywhere. Input (T, m), output the normalized call price c = C/S₀, with m = K/S₀. Inputs are rescaled by fixed constants inside the network.
- **Loss.** Relative squared price error on the training quotes, plus a squared hinge penalty for each no-arbitrage condition written as g ≥ 0: butterfly ∂²c/∂m² ≥ 0, calendar ∂c/∂T + qc + (r − q)m ∂c/∂m ≥ 0, bull spread −e^(−rT) ≤ ∂c/∂m ≤ 0, and the price lower bound c ≥ max(0, e^(−qT) − m e^(−rT)). Weights λ = 10, 2, 1, 10. The penalties are evaluated with autograd at 2,000 random collocation points, redrawn every epoch over the quoted (T, m) box.
- **Training.** Full-batch Adam, learning rate 3e-3 with cosine decay to 1e-5, 4,000 epochs. The baseline is the same network, seed and schedule without the penalties.
- **Local vol.** σ²_loc = 2 (∂c/∂T + qc + (r − q) m ∂c/∂m) / (m² ∂²c/∂m²). Nodes with a non-positive numerator or a denominator at or below 1e-6 are masked, not clipped.
- **Quadratic baseline.** For each expiry, σ²(m) = a m² + b m + c fit to the training quotes' implied vols. For an unseen expiry, total variance σ²T is interpolated linearly in T at fixed forward moneyness between the two neighbouring fits.
- **Scoring.** Model prices are converted to Black-Scholes implied vols. A price at or below intrinsic has no implied vol; those quotes (about 15% for the networks) are excluded and the excluded share is reported.

## Data

SPY option chain from Yahoo Finance through yfinance, captured 30 September 2026 at 23:52 UTC (after the US close), spot $762.63. The loader keeps expiries from 0.02 to 1.5 years, strikes within ±20% of spot, quotes with a bid, an ask above the bid, open interest of at least 10 and a spread of at most 25% of the mid. Calls are used above spot. Puts below spot are converted to calls with put-call parity. Prices are bid-ask mids divided by spot. That leaves 2,179 quotes on 19 expiries (8 to 477 days). r = 4.3% (3-month Treasury) and q = 1.2% (S&P 500 dividend yield) are flat constants entered by hand.

The filtered snapshot is committed (`data/options_cache/spy_cleaned.csv`) so the results can be reproduced. It is derived from Yahoo Finance data and is included for research and education only. `python -m src.data_loader` overwrites it with a new live snapshot, which changes every number above.

## Reproduce

Python 3.12. From the repo root:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                    # unit tests, no market data needed (~10 s)
python -m scripts.sanity_test       # Dupire formula on an exact Black-Scholes surface
python -m src.train                 # shipped checkpoints, seed 42 (~6 min on a laptop CPU)
python -m scripts.eval_iv_rmse      # results/results.json
python -m scripts.run_seeds --variants baseline pinn pinn_wide pinn_vega   # results/seed_results.json (~75 min)
python -m scripts.holdout_expiries  # results/holdout_expiries.json (~30 min)
python -m scripts.make_figure       # docs/local_vol.png
streamlit run app.py
```

`requirements.txt` pins the versions used. `requirements.lock` lists the full environment. numpy must be 2.x for the current Streamlit.

`scripts/sanity_test.py` passes an exact Black-Scholes call surface (σ = 20%) through the same derivative and local-vol code the app uses, and recovers 20% with a maximum error of 5.2e-15. It checks the formula and the autograd code, not a trained network.

## Layout

```
app.py                     Streamlit app: results, slice explorer, local vol, held-out errors
src/config.py              rates, penalty weights, split, audit grid, paths
src/pinn_model.py          the network
src/loss_functions.py      data loss, autograd derivatives, penalties
src/train.py               training (variants: baseline, pinn, pinn_wide, pinn_vega)
src/surface.py             split, checkpoint loading, residuals, violation rates, local vol, implied vols
src/quadratic.py           per-expiry quadratic baseline and its interpolation in T
src/bs_utils.py            Black-Scholes price, vega, implied vol
src/data_loader.py         download and filter the chain
scripts/                   evaluation, seed study, held-out expiries, sanity test, README figure
tests/                     unit tests
data/, models/, results/   snapshot, checkpoints, outputs
```

## Limitations

- SPY options are American. Put-call parity and Dupire assume European exercise, so the early-exercise premium biases the converted puts. This is not corrected.
- The constraints are soft. They reduce violations where collocation points land and guarantee nothing elsewhere.
- One after-hours snapshot, flat r and q, and a loss that ignores the bid-ask spread.
- The loss is on price, so short-dated, low-vega options carry large implied-vol errors that the loss barely sees.
- Local volatility divides by a second derivative and is noisy where quotes are sparse. Maturities under 0.10 years are left out of the local-vol plots.

## References

Dupire (1994), *Pricing with a smile*. Breeden and Litzenberger (1978), *Prices of state-contingent claims implicit in option prices*. Raissi, Perdikaris and Karniadakis (2019), *Physics-informed neural networks*. Gatheral and Jacquier (2014), *Arbitrage-free SVI volatility surfaces*.
