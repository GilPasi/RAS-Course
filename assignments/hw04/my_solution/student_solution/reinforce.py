
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from networks import setup_policy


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


def sample_action(network, state):
    mean, std = network(state)

    distribution = torch.distributions.Normal(mean, std)

    raw_action = distribution.sample()
    action = torch.tanh(raw_action)

    correction = 2 * (
        math.log(2)
        - raw_action
        - F.softplus(-2 * raw_action)
    )

    log_prob = (
        distribution.log_prob(raw_action) - correction
    ).sum()

    return action.detach().cpu().numpy(), log_prob


def calculate_policy_loss(log_probs, returns, gamma):
    log_probs = torch.stack(log_probs)
    returns = torch.tensor(returns, dtype=torch.float32)

    discounts = torch.tensor(
        [gamma ** t for t in range(len(returns))],
        dtype=torch.float32
    )

    loss = -(discounts * returns * log_probs).sum()

    return loss


def calculate_return(rewards, gamma):
    current_result = 0
    results = []

    for reward in reversed(rewards):
        current_result = reward + gamma * current_result
        results.append(current_result)

    return results[::-1]


def reinforce(env, gamma: float, max_steps,
              episodes_per_update, seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    network, optimizer = setup_policy()

    total_steps = 0
    total_episodes = 0
    update_count = 0
    training_logs = []

    start_time = time.perf_counter()

    while total_steps < max_steps:
        episode_count = 0
        episode_losses = []
        batch_returns = []

        while episode_count < episodes_per_update:
            terminated = False
            truncated = False
            rewards = []
            log_probs = []

            observation, _ = env.reset(
                seed=seed + total_episodes
            )

            state = torch.tensor(
                observation, dtype=torch.float32
            )

            while not truncated and not terminated:

                action, log_prob = sample_action(
                    network, state
                )

                log_probs.append(log_prob)

                observation, reward, terminated, truncated, info = (
                    env.step(action)
                )

                rewards.append(reward)

                state = torch.tensor(
                    observation, dtype=torch.float32
                )

                total_steps += 1

            returns = calculate_return(rewards, gamma)

            loss = calculate_policy_loss(
                log_probs, returns, gamma
            )

            episode_losses.append(loss)

            episode_count += 1
            total_episodes += 1

            episode_return = sum(rewards)
            batch_returns.append(episode_return)

            training_logs.append({
                "method": "reinforce",
                "seed": seed,
                "episode": total_episodes,
                "total_steps": total_steps,
                "episode_return": episode_return,
                "episode_length": len(rewards),
                "elapsed_time": (
                    time.perf_counter() - start_time
                )
            })

        batch_loss = torch.stack(episode_losses).mean()

        update_policy(network, optimizer, batch_loss)

        update_count += 1

        print(
            f"Update: {update_count:3d} | "
            f"Steps: {total_steps:7d} | "
            f"Mean return: {np.mean(batch_returns):8.2f} | "
            f"Loss: {batch_loss.item():10.2f}",
            flush=True
        )

    return network, training_logs
