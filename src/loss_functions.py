import torch
import torch.nn.functional as F


def get_derivatives(c: torch.Tensor, x: torch.Tensor):
    grads = torch.autograd.grad(c, x, grad_outputs=torch.ones_like(c), create_graph=True)[0]
    dc_dT = grads[:, 0:1]
    dc_dm = grads[:, 1:2]
    d2c_dm2 = torch.autograd.grad(dc_dm, x, grad_outputs=torch.ones_like(dc_dm), create_graph=True)[0][:, 1:2]
    return dc_dT, dc_dm, d2c_dm2


def compute_pinn_loss(
    model,
    x_data: torch.Tensor,
    c_mkt: torch.Tensor,
    x_colloc: torch.Tensor,
    r: float = 0.043,
    q: float = 0.012,
    lambdas: dict | None = None,
):
    if lambdas is None:
        lambdas = {"fly": 10.0, "cal": 2.0, "bull": 1.0, "bounds": 1.0}

    c_pred = model(x_data)
    loss_data = torch.mean(((c_pred - c_mkt) / (c_mkt + 0.01)) ** 2)

    x_c = x_colloc.detach().clone().requires_grad_(True)
    T_c = x_c[:, 0:1]
    m_c = x_c[:, 1:2]

    c_c = model(x_c)
    dc_dT, dc_dm, d2c_dm2 = get_derivatives(c_c, x_c)

    # 1. Butterfly / risk-neutral density: d2c/dm2 >= 0
    loss_fly = torch.mean(F.relu(-d2c_dm2) ** 2)

    # 2. Calendar spread: dc/dT + q*c + (r - q)*m*dc/dm >= 0
    cal_num = dc_dT + q * c_c + (r - q) * m_c * dc_dm
    loss_cal = torch.mean(F.relu(-cal_num) ** 2)

    # 3. Bull spread: -exp(-r*T) <= dc/dm <= 0
    bull_upper = F.relu(dc_dm) ** 2
    bull_lower = F.relu(-torch.exp(-r * T_c) - dc_dm) ** 2
    loss_bull = torch.mean(bull_upper + bull_lower)

    # 4. Price lower bounds: c >= max(0, exp(-q*T) - m*exp(-r*T))
    intrinsic = torch.clamp(torch.exp(-q * T_c) - m_c * torch.exp(-r * T_c), min=0.0)
    loss_bounds = torch.mean(F.relu(intrinsic - c_c) ** 2 + F.relu(-c_c) ** 2)

    total_loss = (
        loss_data
        + lambdas["fly"] * loss_fly
        + lambdas["cal"] * loss_cal
        + lambdas["bull"] * loss_bull
        + lambdas["bounds"] * loss_bounds
    )

    components = {
        "total": float(total_loss.item()),
        "data": float(loss_data.item()),
        "fly": float(loss_fly.item()),
        "cal": float(loss_cal.item()),
        "bull": float(loss_bull.item()),
        "bounds": float(loss_bounds.item()),
    }
    return total_loss, components
