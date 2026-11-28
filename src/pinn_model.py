
"""MLP mapping (T, m) to the normalized call price c = C / S0."""
import torch
import torch.nn as nn


class OptionPricingPINN(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=4):
        super().__init__()
        layers = [nn.Linear(2, hidden_dim), nn.Softplus()]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Softplus()])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # Hand-picked affine rescale so both inputs are O(1): the quoted T in [0.02, 1.31]
        # maps to [-1.2, 2.0] and m in [0.80, 1.20] to [-1.7, 1.7]. Not fitted to the data;
        # saved checkpoints depend on these constants, so changing them means retraining.
        T_std = (x[:, 0:1] - 0.5) / 0.4
        m_std = (x[:, 1:2] - 1.0) / 0.12
        x_std = torch.cat([T_std, m_std], dim=1)
        return self.net(x_std)
