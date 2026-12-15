import gymnasium as gym
import torch
from torch import nn
import random
import copy
from collections import deque
import numpy as np

def convert_batch_to_tensors(batch):
    states = []
    actions = []
    rewards = []
    next_states = []
    continued = []
    for experience in batch:
        state, action, reward, next_state, has_continued = experience
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        next_states.append(next_state)
        continued.append(has_continued)
    return (
        torch.tensor(np.array(states)),
        torch.tensor(actions),
        torch.tensor(rewards, dtype=torch.float32),
        torch.tensor(np.array(next_states)),
        torch.tensor(continued, dtype=torch.float32),
    )

q_network = nn.Sequential(
    nn.Linear(8, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 4),
)

target_network = copy.deepcopy(q_network)
optimizer = torch.optim.Adam(q_network.parameters(), lr=0.001)
loss_function = nn.MSELoss()
discount = 0.99
epsilon = 1.0
memory = deque(maxlen=50000)
batch_size = 64
total_steps = 0

env = gym.make("LunarLander-v3")

for episode in range(300):
    observation, info = env.reset()
    total_reward = 0
    episode_over = False

    while not episode_over:
        with torch.no_grad():
            state = torch.tensor(observation)
            q_values = q_network(state)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = q_values.argmax().item()

        next_observation, reward, terminated, truncated, info = env.step(action)
        memory.append((observation, action, reward, next_observation, not terminated))

        # learn from a random batch of past experiences
        if len(memory) >= batch_size:
            batch = random.sample(memory, batch_size)
            states, actions, rewards, next_states, continued = convert_batch_to_tensors(batch)

            q_values_taken = q_network(states)[torch.arange(batch_size), actions]

            with torch.no_grad():
                next_best = target_network(next_states).max(dim=1).values
                targets = rewards + discount * next_best * continued

            loss = loss_function(q_values_taken, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_steps = total_steps + 1
        if total_steps % 1000 == 0:
            target_network.load_state_dict(q_network.state_dict())

        observation = next_observation
        total_reward = total_reward + reward
        episode_over = terminated or truncated

    epsilon = max(0.05, epsilon * 0.95)
    print("Episode", episode, "epsilon", round(epsilon, 2), "total reward", round(total_reward, 1))

env.close()