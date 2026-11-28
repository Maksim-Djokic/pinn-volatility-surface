"""Data loss, autograd derivatives and the static-arbitrage penalties used in training."""
import torch
import torch.nn.functional as F

from src.config import Q_DIV, R_RATE


def data_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.mean(((y_pred - y_true) / (y_true + 0.01)) ** 2)

def get_derivatives(c: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grads = torch.autograd.grad(c, x, torch.ones_like(c), create_graph=True)[0]
    dc_dT, dc_dm = grads[:, 0:1], grads[:, 1:2]
    d2c_dm2 = torch.autograd.grad(dc_dm, x, torch.ones_like(dc_dm), create_graph=True)[0][:, 1:2]
    return dc_dT, dc_dm, d2c_dm2

def calculate_penalties(c: torch.Tensor, x: torch.Tensor, dc_dT: torch.Tensor, dc_dm: torch.Tensor,
                        d2c_dm2: torch.Tensor, r: float = R_RATE, q: float = Q_DIV) -> tuple[torch.Tensor, ...]:
    """Squared hinge penalty for each condition; zero when the condition holds everywhere."""
    m_ten = x[:, 1:2]
    T_ten = x[:, 0:1]

    loss_fly = torch.mean(F.relu(-d2c_dm2) ** 2)

    drift = dc_dT + q * c + (r - q) * m_ten * dc_dm
    loss_cal = torch.mean(F.relu(-drift) ** 2)

    lower_bound_slope = -torch.exp(-r * T_ten)
    loss_bull = torch.mean(F.relu(dc_dm) ** 2 + F.relu(lower_bound_slope - dc_dm) ** 2)

    intrinsic = torch.clamp(torch.exp(-q * T_ten) - m_ten * torch.exp(-r * T_ten), min=0.0)
    loss_bounds = torch.mean(F.relu(intrinsic - c) ** 2 + F.relu(-c) ** 2)

    return loss_fly, loss_cal, loss_bull, loss_bounds
