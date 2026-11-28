"""Black-Scholes recovery test for the autograd Dupire extraction.

Feeds an exact Black-Scholes call surface (constant vol) through the same derivative and
local-vol functions the app uses (src.surface.derivatives and src.surface.local_vol). If they
are right, the recovered local vol equals the input vol up to numerical error. Runs in
float64, because second derivatives in float32 can miss a tight tolerance.

This checks the formula and the autograd code, not a trained network.
Writes results/sanity_test.json.

Usage (from the repo root):
    python -m scripts.sanity_test
"""
import json
import sys

import numpy as np
import torch

from src.config import Q_DIV, R_RATE, RESULTS_DIR
from src.surface import derivatives, local_vol

VOL = 0.20
TOL = 1e-6


class AnalyticalBS(torch.nn.Module):
    """Normalized BS call c = C/S0 as a function of x = [T, m], m = K/S0."""

    def __init__(self, vol=VOL, r=R_RATE, q=Q_DIV):
        super().__init__()
        self.vol, self.r, self.q = vol, r, q

    def forward(self, x):
        T, m = x[:, 0:1], x[:, 1:2]
        sq = self.vol * torch.sqrt(T)
        d1 = (-torch.log(m) + (self.r - self.q + 0.5 * self.vol ** 2) * T) / sq
        d2 = d1 - sq
        cdf = lambda v: 0.5 * (1.0 + torch.erf(v / np.sqrt(2.0)))
        return torch.exp(-self.q * T) * cdf(d1) - m * torch.exp(-self.r * T) * cdf(d2)


def recovered_vol():
    T_mesh, m_mesh = np.meshgrid(np.linspace(0.1, 1.0, 50), np.linspace(0.8, 1.2, 50))
    T, m = T_mesh.ravel(), m_mesh.ravel()
    c, c_T, c_m, c_mm = derivatives(AnalyticalBS().double(), T, m, dtype=torch.float64)
    return local_vol(m, c, c_T, c_m, c_mm)


def main():
    vol = recovered_vol()
    n_nan = int(np.isnan(vol).sum())
    err = np.abs(vol - VOL)
    print("=== Black-Scholes Dupire recovery (float64, 50 x 50 grid) ===")
    print(f"Input vol          : {VOL:.6f}")
    print(f"Recovered mean     : {np.nanmean(vol):.6f}")
    print(f"Max abs error      : {np.nanmax(err):.3e}")
    print(f"NaN nodes          : {n_nan}")

    passed = bool(n_nan == 0 and np.nanmax(err) < TOL)
    (RESULTS_DIR / "sanity_test.json").write_text(json.dumps(
        {"input_vol": VOL, "grid": "50 x 50, T 0.1-1.0, m 0.8-1.2, float64", "max_abs_error": float(np.nanmax(err)),
         "nan_nodes": n_nan, "passed": passed}, indent=2))
    if passed:
        print("PASSED")
        return 0
    print("FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
