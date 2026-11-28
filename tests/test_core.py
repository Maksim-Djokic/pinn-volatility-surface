"""Tests that need no market data. Run from the repo root: python -m pytest"""
import numpy as np
import pandas as pd
import torch

from scripts.sanity_test import VOL, recovered_vol
from src.bs_utils import bs_call_norm, implied_vol
from src.config import Q_DIV, R_RATE
from src.loss_functions import calculate_penalties, get_derivatives
from src.pinn_model import OptionPricingPINN
from src.surface import derivatives, local_vol, residuals, split_quotes
from src.train import parse_variant, train_model


def synthetic_quotes(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Black-Scholes prices with a small smile, on a random (T, m) cloud."""
    rng = np.random.default_rng(seed)
    T = rng.uniform(0.05, 1.0, n)
    m = rng.uniform(0.85, 1.15, n)
    iv = 0.2 + 0.3 * (m - 1.0) ** 2
    return pd.DataFrame({"T": T, "moneyness": m, "normalized_price": bs_call_norm(iv, m, T)})


def test_penalties_are_non_negative():
    torch.manual_seed(0)
    x = (torch.rand(300, 2) * torch.tensor([0.95, 0.3]) + torch.tensor([0.05, 0.85])).requires_grad_(True)
    c = OptionPricingPINN()(x)
    for p in calculate_penalties(c, x, *get_derivatives(c, x)):
        assert p.item() >= 0.0


def test_penalties_vanish_on_an_arbitrage_free_surface():
    x = torch.tensor([[0.3, 0.9], [0.5, 1.0], [1.0, 1.1]], dtype=torch.float64, requires_grad=True)
    T, m = x[:, 0:1], x[:, 1:2]
    sq = 0.2 * torch.sqrt(T)
    d1 = (-torch.log(m) + (R_RATE - Q_DIV + 0.02) * T) / sq
    cdf = lambda v: 0.5 * (1 + torch.erf(v / np.sqrt(2)))
    c = torch.exp(-Q_DIV * T) * cdf(d1) - m * torch.exp(-R_RATE * T) * cdf(d1 - sq)
    for p in calculate_penalties(c, x, *get_derivatives(c, x)):
        assert p.item() < 1e-12


def test_derivatives_match_analytic_function():
    # c = T * m^3  ->  dc/dT = m^3, dc/dm = 3 T m^2, d2c/dm2 = 6 T m
    x = torch.tensor([[0.5, 1.1], [1.0, 0.9]], dtype=torch.float64, requires_grad=True)
    T, m = x[:, 0:1], x[:, 1:2]
    c_T, c_m, c_mm = get_derivatives(T * m ** 3, x)
    torch.testing.assert_close(c_T, m ** 3)
    torch.testing.assert_close(c_m, 3 * T * m ** 2)
    torch.testing.assert_close(c_mm, 6 * T * m)


def test_split_has_no_overlap_and_is_fixed():
    df = synthetic_quotes()
    df_train, df_test = split_quotes(df)
    assert set(df_train.index).isdisjoint(df_test.index)
    assert len(df_train) + len(df_test) == len(df)
    assert split_quotes(df)[1].index.equals(df_test.index)


def test_init_seed_changes_weights_but_training_is_deterministic():
    df = synthetic_quotes()
    a = train_model("pinn", seed=0, epochs=2, n_col=50, log_every=0, df=df)
    b = train_model("pinn", seed=0, epochs=2, n_col=50, log_every=0, df=df)
    c = train_model("pinn", seed=1, epochs=2, n_col=50, log_every=0, df=df)
    assert torch.equal(a.net[0].weight, b.net[0].weight)
    assert not torch.equal(a.net[0].weight, c.net[0].weight)


def test_variant_names():
    assert parse_variant("pinn_wide_vega") == {"penalties": True, "wide": True, "vega": True, "hard": False}
    assert parse_variant("baseline") == {"penalties": False, "wide": False, "vega": False, "hard": False}


def test_implied_vol_round_trip():
    c = bs_call_norm(0.25, 1.05, 0.5)
    assert abs(implied_vol(c, 1.05, 0.5) - 0.25) < 1e-8
    assert np.isnan(implied_vol(0.0, 1.05, 0.5))  # at or below intrinsic: no implied vol


def test_residuals_flag_a_concave_slice():
    m = np.linspace(0.9, 1.1, 5)
    T = np.full_like(m, 0.5)
    res = residuals(T, m, c=np.full_like(m, 0.05), c_T=np.zeros_like(m), c_m=np.zeros_like(m), c_mm=-np.ones_like(m))
    assert (res["butterfly"] < 0).all()


def test_local_vol_masks_invalid_nodes():
    m = np.ones(2)
    sigma = local_vol(m, c=np.full(2, 0.05), c_T=np.array([0.01, -0.01]), c_m=np.zeros(2), c_mm=np.full(2, 0.5))
    assert np.isfinite(sigma[0]) and np.isnan(sigma[1])  # negative numerator -> masked, not clipped


def test_dupire_recovers_black_scholes_vol():
    # The formula on an analytic BS price, not a trained network.
    assert np.nanmax(np.abs(recovered_vol() - VOL)) < 1e-6


def test_derivatives_helper_shapes():
    out = derivatives(OptionPricingPINN(), np.array([0.2, 0.5]), np.array([0.95, 1.05]))
    assert all(a.shape == (2,) for a in out)


def test_quadratic_fits_an_exact_quadratic_smile_and_interpolates_flat_vol():
    from src.smiles import fit_quadratics, interpolated_iv, smile_iv as quadratic_iv

    m = np.linspace(0.85, 1.15, 9)  # >= 5 strikes per expiry are needed for a fit
    rows = [{"T": T, "moneyness": mi, "market_iv": np.sqrt(0.04 + 0.5 * (mi - 1) ** 2)} for T in (0.25, 0.5) for mi in m]
    df = pd.DataFrame(rows)
    fits = fit_quadratics(df)
    np.testing.assert_allclose(quadratic_iv(fits, df), df["market_iv"], atol=1e-10)
    flat = fit_quadratics(df.assign(market_iv=0.2))
    unseen = pd.DataFrame({"T": [0.4], "moneyness": [1.0]})
    np.testing.assert_allclose(interpolated_iv(flat, unseen), [0.2], atol=1e-10)


def test_data_loader_filters_and_converts_puts(monkeypatch, tmp_path):
    import datetime
    from types import SimpleNamespace

    import src.data_loader as dl

    expiry = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=90)).strftime("%Y-%m-%d")
    calls = pd.DataFrame({"strike": [100.0, 110.0, 130.0], "bid": [3.0, 1.0, 0.1], "ask": [3.2, 1.1, 0.2],
                          "openInterest": [50, 50, 50]})  # 130: outside m range
    puts = pd.DataFrame({"strike": [90.0, 95.0], "bid": [1.0, 0.0], "ask": [1.1, 0.5],
                         "openInterest": [50, 50]})      # 95: no bid
    fake = SimpleNamespace(options=[expiry], option_chain=lambda _: SimpleNamespace(calls=calls, puts=puts))
    monkeypatch.setattr(dl, "spot_price", lambda: 100.0)
    monkeypatch.setattr(dl.yf, "Ticker", lambda _: fake)
    monkeypatch.setattr(dl, "CSV_PATH", tmp_path / "spy.csv")
    monkeypatch.setattr(dl, "MIN_QUOTES", 1)

    df = dl.fetch_and_clean_options()
    assert sorted(df["K"]) == [90.0, 100.0, 110.0]
    put = df[df["type"] == "put_parity"].iloc[0]
    T = put["T"]
    assert abs(put["normalized_price"] - (0.0105 + np.exp(-Q_DIV * T) - 0.9 * np.exp(-R_RATE * T))) < 1e-12
    assert (tmp_path / "spy.csv").exists()


def test_vectorized_implied_vol_matches_inputs_and_flags_bad_prices():
    m = np.array([0.9, 1.0, 1.1, 1.0])
    T = np.array([0.1, 0.5, 1.0, 0.5])
    iv = np.array([0.3, 0.2, 0.15, 0.2])
    c = bs_call_norm(iv, m, T)
    c[3] = 2.0  # above the discounted stock: no implied vol exists
    out = implied_vol(c, m, T)
    np.testing.assert_allclose(out[:3], iv[:3], atol=1e-10)
    assert np.isnan(out[3])


def test_upper_bound_residual():
    T, m = np.array([0.5]), np.array([1.0])
    res = residuals(T, m, c=np.array([1.5]), c_T=np.zeros(1), c_m=-np.full(1, 0.5), c_mm=np.ones(1))
    assert res["price_upper"][0] < 0


def test_hard_floor_holds_by_construction():
    torch.manual_seed(0)
    model = OptionPricingPINN(hard_floor=True)
    with torch.no_grad():
        for layer in model.net:
            if isinstance(layer, torch.nn.Linear):
                layer.weight.normal_(0, 3)  # an arbitrary, badly scaled network
    T = np.random.default_rng(0).uniform(0.02, 1.5, 2000)
    m = np.random.default_rng(1).uniform(0.6, 1.5, 2000)
    c, *_ = derivatives(model, T, m)
    lower = np.maximum(0.0, np.exp(-Q_DIV * T) - m * np.exp(-R_RATE * T))
    assert (c > lower).all()
    assert parse_variant("pinn_hard")["hard"]


def test_svi_recovers_an_exact_svi_smile():
    from src.smiles import fit_svi, smile_iv, svi_total_variance

    T, params = 0.5, (0.01, 0.1, -0.6, 0.02, 0.1)
    m = np.linspace(0.82, 1.18, 25)
    k = np.log(m) - (R_RATE - Q_DIV) * T
    df = pd.DataFrame({"T": T, "moneyness": m, "market_iv": np.sqrt(svi_total_variance(params, k) / T)})
    np.testing.assert_allclose(smile_iv(fit_svi(df), df), df["market_iv"], atol=1e-5)


def test_common_mask_scores_every_model_on_the_same_quotes():
    from scripts.scoring import common_mask, score

    df = pd.DataFrame({"spot": 100.0, "normalized_price": [0.05, 0.04, 0.03], "T": 0.5, "moneyness": 1.0})
    iv_mkt = np.array([0.20, 0.20, 0.20])
    ivs = {"a": np.array([0.21, np.nan, 0.20]), "b": np.array([0.22, 0.30, np.nan])}
    prices = {"a": np.array([0.05, 0.0, 0.03]), "b": np.array([0.06, 0.04, 0.0])}
    mask = common_mask(iv_mkt, ivs)
    assert mask.tolist() == [True, False, False]
    s = score(ivs, prices, df, iv_mkt, mask)
    assert abs(s["a"]["iv_rmse"] - 1.0) < 1e-9 and abs(s["b"]["iv_rmse"] - 2.0) < 1e-9  # same quote for both
    assert abs(s["a"]["coverage"] - 200 / 3) < 1e-9
    assert abs(s["b"]["price_rmse_usd"] - np.sqrt((1.0 ** 2 + 0 + 3.0 ** 2) / 3)) < 1e-9  # all quotes, in $
