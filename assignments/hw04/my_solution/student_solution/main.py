
import gymnasium as gym
import torch

from networks import setup_networks
from reinforce import update_policy, update_value


def main():
    env = gym.make("Swimmer-v5")

    policy, value, policy_optimizer, value_optimizer = setup_networks()

    observation, info = env.reset()
    state = torch.tensor(observation, dtype=torch.float32)

    with torch.no_grad():
        mean, std = policy(state)
        state_value = value(state)

    print("Observation:", observation)
    print("Policy mean:", mean)
    print("Policy std:", std)
    print("State value:", state_value)

    env.close()


if __name__ == "__main__":
    main()
