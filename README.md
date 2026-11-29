# Arbitrage-aware SPY volatility surface with a physics-informed network

[![tests](https://github.com/Maksim-Djokic/pinn-volatility-surface/actions/workflows/tests.yml/badge.svg)](https://github.com/Maksim-Djokic/pinn-volatility-surface/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)

Live demo: **[pinn-vol-surface.streamlit.app](https://pinn-vol-surface.streamlit.app/)** · Maksim Djokic · [GitHub](https://github.com/Maksim-Djokic) · [LinkedIn](https://www.linkedin.com/in/maksim-djokic-815388402/)

A neural network that prices one day of SPY options as a single surface, trained so that it does not produce negative probabilities, with Dupire local volatility read off its derivatives.

**Butterfly violations 30% → 0.25%** (without vs with penalties) · **IV error 0.46 vs 0.41 vol points** (hard floor vs per-expiry SVI, same 335 test quotes) · **100% vs 84–85% of test quotes priced** · **Dupire code check 5.2 × 10⁻¹⁵** (5 training seeds; all from `results/*.json`).

![The app's Results tab](docs/app.png)

A neural network fitted to one day of SPY option quotes (2,179 quotes, 19 expiries) as a single call-price surface c(T, m). It is trained PINN-style: the static no-arbitrage conditions are enforced as autograd penalties at collocation points, as in Raissi et al.'s physics-informed neural networks, except that here the constraints are inequalities rather than a PDE residual. Dupire local volatility is read off the network's derivatives.

**In short** (5 training seeds; every model scored on the same quotes)

- **Hard floor.** Building the price floor into the network output brings it within 0.05 vol points of per-expiry SVI on the common quotes (0.46 vs 0.41; quadratic 0.45). It prices every quote with the lowest dollar error of any model ($0.70 vs $0.82 for SVI), and on six expiries it never saw it scores 0.44 against 0.41 for SVI. The trade-off: over every test quote, including the short-dated ones the other networks cannot price, SVI's error is less than half of it (0.39 vs 0.91), and the hard floor's local vol shows an artifact along the forward.
- **Soft penalties.** They cut negative risk-neutral density from 29.97% to 0.25% of the quoted (T, m) grid, and Dupire local vol becomes defined on 100% of the grid instead of 72% (seed-42 checkpoints). They do not buy accuracy: 2.45 vs 2.23 vol points for the unpenalized network, against 0.41 for SVI.

![Dupire local volatility of the three shipped networks](docs/local_vol.png)

*Local volatility from the shipped seed-42 checkpoints. Without penalties, the price curve is concave in strike below m ≈ 0.92 at every maturity. That is a negative density, so local vol is undefined there. The soft penalties give a clean surface. The hard floor fits prices best, but its smoothed floor bends sharply at the forward, and local vol shows a ridge along it.*

## Validation

The project is built to be checked, not trusted:

- **Analytic check.** `scripts/sanity_test.py` passes an exact Black-Scholes surface (σ = 20%) through the same autograd and Dupire code the app uses, and recovers 20% with a maximum error of 5.2e-15 (`results/sanity_test.json`). This checks the formula and the derivative code, not a trained network.
- **Constraint audit.** Each no-arbitrage condition is measured on a 100 × 100 (T, m) grid, inside the quoted range and on an extended strike range, for every seed.
- **Baselines.** The networks are compared with an unpenalized twin (same network and seed) and with two per-expiry smile fits: a quadratic in implied variance, and raw SVI (Gatheral).
- **One set of quotes.** Implied-vol error is computed on the 335 of 436 test quotes where every model has an implied vol, so no model gets to skip its hard cases. Coverage and a dollar price error over all 436 quotes are reported next to it.
- **Held-out expiries.** Six whole expiries are removed from training, to test pricing at a maturity with no quotes.
- **Tests.** 18 unit tests (`tests/`) and CI on every push.

## Results

Means ± std over 5 training seeds on one fixed 80/20 split of quotes; the seeds vary initialization and collocation sampling. All numbers come from `results/*.json`.

**Static arbitrage, % of a 100 × 100 grid over the quoted range**

| Condition | No penalties | Soft penalties | Hard floor |
|---|---|---|---|
| Butterfly, ∂²c/∂m² ≥ 0 | 29.97 ± 17.50 | 0.25 ± 0.09 | 0.03 (± <0.01) |
| Calendar | 1.19 ± 2.35 | 1.10 ± 2.46 | 0 |
| Bull spread, ∂c/∂m ≤ 0 | 2.80 ± 1.85 | 3.09 ± 1.86 | 0 |
| Bull spread, ∂c/∂m ≥ −e^(−rT) | 0.20 ± 0.37 | 0.31 ± 0.63 | 0 |
| Lower bound, c ≥ max(0, e^(−qT) − m e^(−rT)) | 10.06 ± 2.83 | 8.43 ± 0.95 | 0 (by construction) |
| Upper bound, c ≤ e^(−qT) | 0 | 0 | 0 |
| Butterfly, strikes extended to m 0.6 to 1.5 | 34.63 ± 13.35 | 2.32 ± 1.90 | 0.63 ± 1.35 |
| Lower bound, m 0.6 to 1.5 | 29.70 ± 5.62 | 12.62 ± 8.42 | 0 (by construction) |

The per-expiry quadratic and SVI fits have 0% butterfly and calendar violations inside each expiry's quoted strikes, but each is 19 separate curves, not a surface.

**Fit**

| Model | IV RMSE, common quotes | Coverage | IV RMSE, every quote it prices | Price RMSE, all quotes | IV RMSE, held-out expiries |
|---|---|---|---|---|---|
| Per-expiry SVI | **0.41** | 100% | **0.39** | $0.82 | **0.41** |
| Per-expiry quadratic | 0.45 | 100% | 0.40 | $0.84 | 0.44 |
| Hard floor | 0.46 ± 0.02 | 100% | 0.91 ± 0.23 | **$0.70 ± 0.03** | 0.44 ± 0.09 |
| Soft penalties | 2.45 ± 0.55 | 85 ± 2% | 2.76 ± 0.52 | $3.62 ± 1.00 | 2.13 ± 0.45 |
| No penalties | 2.23 ± 0.55 | 84 ± 3% | 2.50 ± 0.39 | $3.59 ± 1.17 | 1.95 ± 0.44 |

IV RMSE is in vol points (1 = 1% of implied vol). "Common quotes" are the 335 of 436 test quotes where the market, both smiles and every network have an implied vol; a price at or below intrinsic has none. "Every quote it prices" is only comparable between rows with the same coverage. Price RMSE is in dollars per share at spot $762.63, over all 436 test quotes. Held-out expiries: six interior expiries (22 to 442 days) removed from training, scored on the 536 of 676 held-out quotes where every model has an implied vol; the smiles are interpolated in total variance between neighbouring expiries. There, too, the hard floor has the lowest price error ($0.60 ± 0.08 vs $0.68 for SVI).

How to read this:

- **The soft networks underfit.** Train and test errors are close (1.31 vs 1.40 penalized and 1.56 vs 1.64 unpenalized, for the seed-42 checkpoints). The hard floor uses the same network, data and training and changes only the output. That cuts the error five-fold, which suggests the soft networks spend their capacity learning the intrinsic-value kink.
- **On the common quotes, the hard floor ties the smiles.** For the seed-42 checkpoint, the 95% bootstrap interval of its RMSE minus SVI's is [−0.02, 0.06] vol points.
- **Unseen maturities.** On six held-out expiries the hard floor (0.44 ± 0.09) matches the interpolated quadratic (0.44) and comes close to SVI (0.41), so a single surface prices a missing maturity about as well as interpolating neighbouring smiles.
- **SVI still wins where the hard floor is weakest.** On all quotes, including the short-dated ones that no other network can price, SVI's error is less than half the hard floor's.
- **Two more variants** are in `results/seed_results.json`. `pinn_wide` spreads the collocation points over m 0.6 to 1.5 and changes little. `pinn_vega` weights the price loss by 1/vega², which prices more quotes but has a worse fit.

## Method

- **Network.** MLP, 4 hidden layers of 64 units, Softplus activations (smooth, so second derivatives exist). Input (T, m), output the normalized call price c = C/S₀, with m = K/S₀.
- **Soft penalties.** Squared hinge penalties on each condition written as g ≥ 0: butterfly ∂²c/∂m² ≥ 0; calendar ∂c/∂T + qc + (r − q)m ∂c/∂m ≥ 0; bull spread −e^(−rT) ≤ ∂c/∂m ≤ 0; lower bound. Evaluated with autograd at 2,000 random collocation points, redrawn every epoch over the quoted (T, m) box. Weights λ = 10, 2, 1, 10.
- **Hard floor.** c = w·softplus(intrinsic / w) + 0.1√T · smoothReLU(network), with w = 0.04√T. Both terms are positive, and the first is a smoothed max(0, e^(−qT) − m e^(−rT)), so the lower bound holds for every input. The other conditions remain penalties. Two simpler versions stalled during training; `src/pinn_model.py` explains why.
- **Training.** Relative squared price error plus the penalties. Full-batch Adam, learning rate 3e-3 with cosine decay to 1e-5, 4,000 epochs. Penalty weights, epochs, learning rate and network size were set by hand during development, with no separate validation split.
- **Local vol.** σ²_loc = 2 (∂c/∂T + qc + (r − q) m ∂c/∂m) / (m² ∂²c/∂m²). Undefined nodes are masked, not clipped.
- **Smile baselines.** Fit per expiry on the training quotes. An unseen expiry is filled by interpolating total variance σ²T linearly in T at fixed forward moneyness.

## Data

SPY option chain from Yahoo Finance via yfinance, captured 30 September 2026 at 23:52 UTC (after the US close), spot $762.63. Expiries from 8 to 477 days and strikes from 80% to 120% of spot. Quotes need a bid, an ask above the bid, open interest of at least 10, and a spread of at most 25% of the mid. Calls are used above spot; puts below spot are converted to calls with put-call parity. Prices are bid-ask mids divided by spot. r = 4.3% (3-month Treasury) and q = 1.2% (S&P 500 dividend yield) are flat constants entered by hand.

The filtered snapshot is committed (`data/options_cache/spy_cleaned.csv`) so the results can be reproduced. It is derived from Yahoo Finance data, is not covered by the code license, and is included for research and education only. `python -m src.data_loader` overwrites it with a new live snapshot, which changes every number above.

## Reproduce

Python 3.12, from the repo root:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                                      # unit tests, no market data (~10 s)
python -m scripts.sanity_test                         # Dupire check on an exact Black-Scholes surface
python -m src.train --variants baseline pinn pinn_hard   # app checkpoints, seed 42 (~15 min on a laptop CPU)
python -m scripts.run_seeds --variants baseline pinn pinn_hard pinn_wide pinn_vega   # trains missing seeds, scores all (~2 h from scratch)
python -m scripts.eval_iv_rmse                        # detailed scores of the seed-42 checkpoints
python -m scripts.holdout_expiries                    # six held-out expiries (~1 h from scratch)
python -m scripts.make_figure                         # docs/local_vol.png
streamlit run app.py
```

Checkpoints are committed, so the scoring steps run in minutes without retraining. Run `run_seeds` before `eval_iv_rmse`: both use the common mask over every network in `models/`.

## Layout

```
app.py                  Streamlit app: results, slice explorer, local vol, held-out errors
src/config.py           rates, penalty weights, training settings, split, audit grid, paths
src/pinn_model.py       the network, with the optional hard price floor
src/loss_functions.py   data loss, autograd derivatives, penalties
src/train.py            training (variants: baseline, pinn, pinn_hard, pinn_wide, pinn_vega)
src/surface.py          split, checkpoint loading, residuals, violation rates, local vol, implied vols
src/smiles.py           per-expiry quadratic and SVI fits, interpolation in T, their arbitrage check
src/bs_utils.py         Black-Scholes price, vega, vectorized implied vol
src/data_loader.py      download and filter the chain
scripts/                scoring, seed study, held-out expiries, sanity test, README figure
tests/                  unit tests
data/ models/ results/  snapshot, checkpoints, outputs
```

## Limitations

- SPY options are American. Put-call parity and Dupire assume European exercise, so the early-exercise premium biases the converted puts. This is not corrected.
- Soft constraints reduce violations where collocation points land and guarantee nothing elsewhere. The hard floor guarantees the lower bound only.
- The hard floor's local vol has an artifact along the forward, where its smoothed floor bends sharply.
- Hyperparameters were set by hand on this one snapshot, with no validation split.
- One after-hours snapshot, flat r and q, and a loss that ignores the bid-ask spread.
- The test split is a random 20% of quotes, so it measures interpolation. The held-out-expiry test covers maturities with no quotes, but only within the quoted strike range.

## References

Dupire (1994), *Pricing with a smile*. Breeden and Litzenberger (1978), *Prices of state-contingent claims implicit in option prices*. Raissi, Perdikaris and Karniadakis (2019), *Physics-informed neural networks*. Gatheral (2004), *A parsimonious arbitrage-free implied volatility parameterization*. Gatheral and Jacquier (2014), *Arbitrage-free SVI volatility surfaces*.

---

Maksim Djokic · aerospace and embedded systems engineering, IPSA Paris (exchange at UC Santa Barbara) · [LinkedIn](https://www.linkedin.com/in/maksim-djokic-815388402/)
