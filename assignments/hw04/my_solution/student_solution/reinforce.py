
import torch


def _update_network(network, optimizer, loss):
    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        network.parameters(), max_norm=10
    )

    optimizer.step()


def update_policy(policy, optimizer, loss):
    _update_network(policy, optimizer, loss)


def update_value(value, optimizer, loss):
    _update_network(value, optimizer, loss)
