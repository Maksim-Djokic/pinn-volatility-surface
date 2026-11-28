"""Black-Scholes recovery test for the autograd Dupire extraction.

Feeds an exact Black-Scholes call surface (constant vol) through the same derivative and
Dupire formulas the app uses. If the formulas are right, the recovered local vol equals the
input vol up to numerical error. Runs in float64, because second derivatives in float32
can miss a tight tolerance.

Usage:
    python scripts/sanity_test.py
"""
import sys

import numpy as np
import torch

VOL, R, Q = 0.20, 0.043, 0.012
TOL = 1e-6


class AnalyticalBS(torch.nn.Module):
    """Normalized BS call c = C/S0 as a function of x = [T, m], m = K/S0."""

    def __init__(self, vol=VOL, r=R, q=Q):
        super().__init__()
        self.vol, self.r, self.q = vol, r, q

    def forward(self, x):
        T, m = x[:, 0:1], x[:, 1:2]
        sq = self.vol * torch.sqrt(T)
        d1 = (-torch.log(m) + (self.r - self.q + 0.5 * self.vol ** 2) * T) / sq
        d2 = d1 - sq
        cdf = lambda v: 0.5 * (1.0 + torch.erf(v / np.sqrt(2.0)))
        return torch.exp(-self.q * T) * cdf(d1) - m * torch.exp(-self.r * T) * cdf(d2)


def main():
    dt = torch.float64
    T_mesh, m_mesh = torch.meshgrid(
        torch.linspace(0.1, 1.0, 50, dtype=dt), torch.linspace(0.8, 1.2, 50, dtype=dt), indexing="ij"
    )
    x = torch.cat([T_mesh.reshape(-1, 1), m_mesh.reshape(-1, 1)], dim=1).requires_grad_(True)

    c = AnalyticalBS()(x)
    g = torch.autograd.grad(c, x, torch.ones_like(c), create_graph=True)[0]
    c_T, c_m = g[:, 0:1], g[:, 1:2]
    c_mm = torch.autograd.grad(c_m, x, torch.ones_like(c_m))[0][:, 1:2]

    m = x[:, 1:2]
    num = 2.0 * (c_T + Q * c + (R - Q) * m * c_m)
    den = m ** 2 * c_mm
    vol = torch.sqrt(num / den)

    n_nan = int(torch.isnan(vol).sum())
    err = (vol - VOL).abs()
    print("=== Black-Scholes Dupire recovery (float64) ===")
    print(f"Input vol          : {VOL:.6f}")
    print(f"Recovered mean     : {vol.nanmean().item():.6f}")
    print(f"Max abs error      : {err.max().item():.3e}")
    print(f"NaN nodes          : {n_nan}")

    if n_nan == 0 and err.max().item() < TOL:
        print("PASSED")
        return 0
    print("FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())