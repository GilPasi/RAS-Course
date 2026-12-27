import argparse
import csv
import json
import platform
import time
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch

from networks import setup_policy
from reinforce import reinforce, actor_critic, sample_action


def evaluate_policy(network, env, num_episodes=10):
    episode_returns = []

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(30000)

        with torch.no_grad():
            for episode in range(num_episodes):
                observation, _ = env.reset(
                    seed=30000 + episode
                )

                terminated = False
                truncated = False
                episode_return = 0

                while not terminated and not truncated:
                    state = torch.tensor(
                        observation, dtype=torch.float32
                    )

                    action, _ = sample_action(network, state)

                    observation, reward, terminated, truncated, _ = (
                        env.step(action)
                    )

                    episode_return += reward

                episode_returns.append(episode_return)

    return episode_returns


def save_logs(logs, path):
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=logs[0].keys()
        )

        writer.writeheader()
        writer.writerows(logs)


def plot_training(logs, output_path, method, show=True):
    steps = [log["total_steps"] for log in logs]
    returns = [log["episode_return"] for log in logs]

    plt.figure(figsize=(10, 5))

    plt.plot(
        steps, returns,
        alpha=0.3,
        label="Episode return"
    )

    window = 10

    if len(returns) >= window:
        moving_average = np.convolve(
            returns,
            np.ones(window) / window,
            mode="valid"
        )

        plt.plot(
            steps[window - 1:],
            moving_average,
            label="Moving average (10 episodes)"
        )

    method_name = (
        "Vanilla REINFORCE"
        if method == "reinforce"
        else "REINFORCE with Baseline"
    )

    plt.xlabel("Environment steps")
    plt.ylabel("Episode return")
    plt.title(f"{method_name} - Swimmer-v5")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(output_path)

    if show:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["reinforce", "actor_critic"],
        default="reinforce"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=500_000
    )

    parser.add_argument(
        "--no-show",
        action="store_true"
    )

    args = parser.parse_args()

    method = args.method
    seed = args.seed
    max_steps = args.max_steps

    gamma = 1.0
    episodes_per_update = 10

    if max_steps <= 0 or max_steps % 10_000 != 0:
        parser.error(
            "--max-steps must be a positive multiple of 10000"
        )

    torch.set_num_threads(1)

    output_dir = (
        Path(__file__).resolve().parent
        / "build"
        / "hw04"
        / method
        / f"seed_{seed}"
        / f"steps_{max_steps}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nMethod: {method}")
    print(f"Seed: {seed}")
    print(f"Max steps: {max_steps}")
    print(f"Output directory: {output_dir}")

    env = gym.make("Swimmer-v5")
    eval_env = gym.make("Swimmer-v5")

    try:
        torch.manual_seed(seed)
        initial_policy, _ = setup_policy()

        print("\nEvaluating initial policy...")

        initial_returns = evaluate_policy(
            initial_policy, eval_env
        )

        print(
            f"Initial mean return: "
            f"{np.mean(initial_returns):.2f}"
        )

        print("\nStarting training...")

        train = (
            reinforce
            if method == "reinforce"
            else actor_critic
        )

        training_start = time.perf_counter()

        policy, logs = train(
            env=env,
            gamma=gamma,
            max_steps=max_steps,
            episodes_per_update=episodes_per_update,
            seed=seed
        )

        training_seconds = (
            time.perf_counter() - training_start
        )

        print("\nEvaluating trained policy...")

        final_returns = evaluate_policy(
            policy, eval_env
        )

        print("\nEvaluation results")

        print(
            f"Before training: "
            f"{np.mean(initial_returns):.2f} +/- "
            f"{np.std(initial_returns, ddof=1):.2f}"
        )

        print(
            f"After training:  "
            f"{np.mean(final_returns):.2f} +/- "
            f"{np.std(final_returns, ddof=1):.2f}"
        )

        improvement = (
            np.mean(final_returns)
            - np.mean(initial_returns)
        )

        print(f"Improvement: {improvement:.2f}")
        print(f"Training time: {training_seconds:.2f} seconds")

        torch.save(
            policy.state_dict(),
            output_dir / "policy.pt"
        )

        save_logs(
            logs,
            output_dir / "training_logs.csv"
        )

        evaluation_logs = []

        for i, episode_return in enumerate(initial_returns):
            evaluation_logs.append({
                "phase": "initial",
                "reset_seed": 30000 + i,
                "episode_return": episode_return
            })

        for i, episode_return in enumerate(final_returns):
            evaluation_logs.append({
                "phase": "final",
                "reset_seed": 30000 + i,
                "episode_return": episode_return
            })

        save_logs(
            evaluation_logs,
            output_dir / "evaluation_logs.csv"
        )

        metadata = {
            "method": method,
            "seed": seed,
            "max_steps": max_steps,
            "gamma": gamma,
            "episodes_per_update": episodes_per_update,
            "critic_updates": (
                20 if method == "actor_critic" else 0
            ),
            "training_seconds": training_seconds,
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "numpy_version": np.__version__,
            "gymnasium_version": gym.__version__,
            "mujoco_version": mujoco.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "architecture": platform.machine(),
            "device": "cpu",
            "torch_threads": torch.get_num_threads()
        }

        with open(output_dir / "metadata.json", "w") as file:
            json.dump(metadata, file, indent=4)

        plot_training(
            logs,
            output_dir / "training_curve.png",
            method,
            show=not args.no_show
        )

        print(f"\nAll results saved to: {output_dir}")

    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()