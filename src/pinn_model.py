import torch
import torch.nn as nn


class OptionPricingPINN(nn.Module):
    def __init__(self, hidden_dim: int = 64, num_layers: int = 4):
        super().__init__()
        layers = [nn.Linear(2, hidden_dim), nn.Softplus(beta=1.0)]
        for _ in range(num_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Softplus(beta=1.0)])
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fixed rescale so both inputs are roughly O(1). The constants were picked by hand, not
        # derived from the data; changing them invalidates any saved checkpoint.
        t_std = (x[:, 0:1] - 0.5) / 0.4
        m_std = (x[:, 1:2] - 1.0) / 0.12
        x_std = torch.cat([t_std, m_std], dim=1)
        return self.net(x_std)
