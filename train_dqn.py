import gymnasium as gym
import torch
from torch import nn
import random

q_network = nn.Sequential(
    nn.Linear(8, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 4),
)

optimizer = torch.optim.Adam(q_network.parameters(), lr=0.001)
loss_function = nn.MSELoss()
discount = 0.99
epsilon = 1.0

env = gym.make("LunarLander-v3")

for episode in range(150):
    observation, info = env.reset()
    total_reward = 0
    episode_over = False

    while not episode_over:
        # choose an action with the network
        state = torch.tensor(observation)
        q_values = q_network(state)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = q_values.argmax().item()

        next_observation, reward, terminated, truncated, info = env.step(action)

        # build the target
        with torch.no_grad():
            next_q_values = q_network(torch.tensor(next_observation))
            if terminated:
                target = torch.tensor(reward)
            else:
                target = reward + discount * next_q_values.max()

        # learn
        loss = loss_function(q_values[action], target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        observation = next_observation
        total_reward = total_reward + reward
        episode_over = terminated or truncated

    epsilon = max(0.05, epsilon * 0.95)
    print("Episode", episode, "epsilon", round(epsilon, 2), "total reward", round(total_reward, 1))

env.close()