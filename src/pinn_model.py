
"""MLP mapping (T, m) to the normalized call price c = C / S0."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import HIDDEN_DIM, NUM_LAYERS, Q_DIV, R_RATE

FLOOR_WIDTH = 0.04  # smoothing width of the hard price floor, times sqrt(T)
TIME_VALUE_SCALE = 0.1  # time value = 0.1 sqrt(T) * smooth_relu(out): keeps the network output O(1)


class OptionPricingPINN(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM, num_layers: int = NUM_LAYERS, hard_floor: bool = False):
        """hard_floor=False: the network output is the price; the lower bound is only penalized.
        hard_floor=True: c = smooth_floor(T, m) + time_value(T, net) with both terms positive, so
        c > max(0, e^(-qT) - m e^(-rT)) for every input, by construction."""
        super().__init__()
        self.hard_floor = hard_floor
        layers = [nn.Linear(2, hidden_dim), nn.Softplus()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Softplus()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Hand-picked affine rescale so both inputs are O(1): the quoted T in [0.02, 1.31]
        # maps to [-1.2, 2.0] and m in [0.80, 1.20] to [-1.7, 1.7]. Not fitted to the data;
        # saved checkpoints depend on these constants, so changing them means retraining.
        T_std = (x[:, 0:1] - 0.5) / 0.4
        m_std = (x[:, 1:2] - 1.0) / 0.12
        x_std = torch.cat([T_std, m_std], dim=1)
        out = self.net(x_std)
        if not self.hard_floor:
            return out
        T, m = x[:, 0:1], x[:, 1:2]
        intrinsic = torch.exp(-Q_DIV * T) - m * torch.exp(-R_RATE * T)
        # w * softplus(x / w) >= max(0, x) and is smooth, so d2c/dm2 exists at the forward.
        # The width grows with sqrt(T) like an option's time value.
        w = FLOOR_WIDTH * torch.sqrt(T)
        # Time value > 0: a smooth ReLU of the output, scaled by 0.1 sqrt(T) so the network works
        # in O(1) units. Two simpler versions stalled in testing at "floor only": softplus(out),
        # which starts at 0.69 (far above OTM prices) and then dies in its exponential tail, and an
        # unscaled smooth ReLU, where Adam's lr-sized first steps overshoot a 0.005-size output.
        time_value = TIME_VALUE_SCALE * torch.sqrt(T) * 0.5 * (out + torch.sqrt(out ** 2 + 0.01))
        return w * F.softplus(intrinsic / w) + time_value
