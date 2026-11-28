"""Run from the repo root: python -m scripts.sanity_test"""
import sys
import numpy as np
import torch


class AnalyticalBS(torch.nn.Module):
    def __init__(self, vol: float = 0.20, r: float = 0.043, q: float = 0.012):
        super().__init__()
        self.vol = vol
        self.r = r
        self.q = q

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_val = x[:, 0:1]
        m_val = x[:, 1:2]
        vol_sqrt_t = self.vol * torch.sqrt(t_val)
        d1 = (-torch.log(m_val) + (self.r - self.q + 0.5 * self.vol**2) * t_val) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
        cdf = lambda v: 0.5 * (1.0 + torch.erf(v / np.sqrt(2.0)))
        return torch.exp(-self.q * t_val) * cdf(d1) - m_val * torch.exp(-self.r * t_val) * cdf(d2)


def run_sanity_test() -> int:
    print("=== Black-Scholes Dupire Recovery Test (Float64) ===")
    target_vol = 0.20
    r, q = 0.043, 0.012
    model = AnalyticalBS(vol=target_vol, r=r, q=q).double()

    t_grid = torch.linspace(0.1, 1.0, 50, dtype=torch.float64)
    m_grid = torch.linspace(0.8, 1.2, 50, dtype=torch.float64)
    t_mesh, m_mesh = torch.meshgrid(t_grid, m_grid, indexing="ij")
    x = torch.cat([t_mesh.reshape(-1, 1), m_mesh.reshape(-1, 1)], dim=1).requires_grad_(True)

    c = model(x)
    grads = torch.autograd.grad(c, x, grad_outputs=torch.ones_like(c), create_graph=True)[0]
    dc_dt = grads[:, 0:1]
    dc_dm = grads[:, 1:2]
    d2c_dm2 = torch.autograd.grad(dc_dm, x, grad_outputs=torch.ones_like(dc_dm))[0][:, 1:2]

    m_col = x[:, 1:2]
    num = 2.0 * (dc_dt + q * c + (r - q) * m_col * dc_dm)
    den = (m_col**2) * d2c_dm2
    recovered_vol = torch.sqrt(num / den)

    valid_mask = ~torch.isnan(recovered_vol) & ~torch.isinf(recovered_vol)
    nan_count = int((~valid_mask).sum().item())
    valid_vols = recovered_vol[valid_mask]

    mean_vol = float(valid_vols.mean().item())
    max_err = float(torch.abs(valid_vols - target_vol).max().item())

    print(f"Target Input Volatility : {target_vol:.6f}")
    print(f"Mean Autograd Recovered : {mean_vol:.6f}")
    print(f"Max Absolute Error      : {max_err:.6e}")
    print(f"NaN / Inf Count         : {nan_count}")

    if nan_count == 0 and max_err < 1e-4:
        print("STATUS: PASSED")
        return 0

    print("STATUS: FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(run_sanity_test())
