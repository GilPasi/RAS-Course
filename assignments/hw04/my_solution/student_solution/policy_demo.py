import argparse
from pathlib import Path

import gymnasium as gym
import torch

from networks import setup_policy
from reinforce import sample_action


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--method",
        choices=["reinforce", "actor_critic"],
        default="reinforce"
    )

    parser.add_argument(
        "--seed", type=int, default=0
    )

    parser.add_argument(
        "--episodes", type=int, default=1
    )

    parser.add_argument(
        "--untrained", action="store_true"
    )

    parser.add_argument(
        "--max-steps", type=int, default=500_000
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    policy, _ = setup_policy()

    if not args.untrained:
        checkpoint_path = (
                Path(__file__).resolve().parent
                / "build"
                / "hw04"
                / args.method
                / f"seed_{args.seed}"
                / f"steps_{args.max_steps}"
                / "policy.pt"
        )

        policy.load_state_dict(
            torch.load(checkpoint_path, map_location="cpu")
        )

        print(f"Loaded policy: {checkpoint_path}")

    policy.eval()

    env = gym.make(
        "Swimmer-v5",
        render_mode="human",
        default_camera_config={"distance": 8.0}
    )

    try:
        with torch.no_grad():

            for episode in range(args.episodes):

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

                    action, _ = sample_action(policy, state)

                    observation, reward, terminated, truncated, _ = (
                        env.step(action)
                    )

                    episode_return += reward

                print(
                    f"Episode {episode + 1} | "
                    f"Return: {episode_return:.2f}"
                )

    finally:
        env.close()


if __name__ == "__main__":
    main()