import gymnasium as gym
import torch
from torch import nn

def choose_action(q_network, observation):
    state = torch.tensor(observation)
    q_values = q_network(state)
    action = q_values.argmax().item()
    return q_values, action

q_network = nn.Sequential(
    nn.Linear(8, 32),
    nn.ReLU(),
    nn.Linear(32, 4),
)

env = gym.make("LunarLander-v3")

observation, info = env.reset(seed=42)
total_reward = 0
episode_over = False

while not episode_over:
    action = choose_action(q_network, observation)[1]
    observation, reward, terminated, truncated, info = env.step(action)
    total_reward = total_reward + reward
    episode_over = terminated or truncated

print("Total reward:", round(total_reward, 1))
env.close()