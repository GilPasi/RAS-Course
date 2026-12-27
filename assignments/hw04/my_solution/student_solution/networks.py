
import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(8, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 2)
        )

        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

        with torch.no_grad():
            self.network[-1].weight.mul_(0.01)

        self.log_std = nn.Parameter(torch.full((2,), -0.5))

    def forward(self, state):
        mean = self.network(state)
        std = self.log_std.clamp(-5, 1).exp()

        return mean, std

class ValueNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(8, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.zeros_(layer.bias)

        with torch.no_grad():
            self.network[-1].weight.mul_(0.01)


    def forward(self, state):
        value = self.network(state)
        return value.squeeze(-1)

def setup_networks():
    policy = PolicyNetwork()
    value = ValueNetwork()

    policy_optimizer = torch.optim.Adam(
        policy.parameters(), lr=0.003
    )

    value_optimizer = torch.optim.Adam(
        value.parameters(), lr=0.01
    )

    return policy, value, policy_optimizer, value_optimizer
