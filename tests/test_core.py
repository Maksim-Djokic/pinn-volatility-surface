"""Tests that need no market data. Run from the repo root: python -m pytest"""
import numpy as np
import pandas as pd
import torch

from scripts.sanity_test import run_sanity_test
from src.loss_functions import compute_pinn_loss, get_derivatives
from src.pinn_model import OptionPricingPINN
from src.train import Q_DIV, R_RATE, bs_call_norm, invert_iv, split_quotes, train


def synthetic_quotes(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = rng.uniform(0.05, 1.0, n)
    m = rng.uniform(0.85, 1.15, n)
    price = [bs_call_norm(0.2, mi, ti) for mi, ti in zip(m, t)]
    return pd.DataFrame({"T": t, "moneyness": m, "normalized_price": price})


def test_loss_components_are_non_negative():
    torch.manual_seed(0)
    df = synthetic_quotes()
    x = torch.tensor(df[["T", "moneyness"]].values, dtype=torch.float32)
    y = torch.tensor(df[["normalized_price"]].values, dtype=torch.float32)
    colloc = torch.rand(200, 2) * torch.tensor([0.95, 0.3]) + torch.tensor([0.05, 0.85])
    _, parts = compute_pinn_loss(OptionPricingPINN(hidden_dim=16, num_layers=2), x, y, colloc)
    for name, value in parts.items():
        assert value >= 0.0, name


def test_derivatives_match_analytic_function():
    # c = T * m^3  ->  dc/dT = m^3, dc/dm = 3 T m^2, d2c/dm2 = 6 T m
    x = torch.tensor([[0.5, 1.1], [1.0, 0.9]], dtype=torch.float64, requires_grad=True)
    t, m = x[:, 0:1], x[:, 1:2]
    dc_dt, dc_dm, d2c_dm2 = get_derivatives(t * m**3, x)
    torch.testing.assert_close(dc_dt, m**3)
    torch.testing.assert_close(dc_dm, 3 * t * m**2)
    torch.testing.assert_close(d2c_dm2, 6 * t * m)


def test_split_has_no_overlap_and_covers_everything():
    df = synthetic_quotes()
    for seed in (42, 7):
        df_train, df_test = split_quotes(df, seed)
        assert set(df_train.index).isdisjoint(df_test.index)
        assert len(df_train) + len(df_test) == len(df)
    # different seeds give different splits (the seed audit relies on this)
    assert not split_quotes(df, 42)[0].index.equals(split_quotes(df, 7)[0].index)


def test_train_runs_on_a_given_split():
    df_train, _ = split_quotes(synthetic_quotes(), 1)
    model = train(df_train, is_pinn=True, epochs=2, seed=1, n_colloc=50)
    assert isinstance(model, OptionPricingPINN)


def test_iv_inversion_round_trip():
    c = bs_call_norm(0.25, 1.05, 0.5, R_RATE, Q_DIV)
    assert abs(invert_iv(c, 1.05, 0.5, R_RATE, Q_DIV) - 0.25) < 1e-6


def test_dupire_formula_recovers_black_scholes_vol():
    # Checks the autograd Dupire formula on an analytic BS price, not on a trained network.
    assert run_sanity_test() == 0
