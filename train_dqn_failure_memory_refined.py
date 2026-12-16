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
failure_memory = deque(maxlen=5000)
failure_batch_size = 8
total_steps = 0
episode_rewards = []
best_average = -1000.0
experiment_name = "failure_memory_refined_3"

env = gym.make("LunarLander-v3")

for episode in range(500):
    observation, info = env.reset()
    total_reward = 0
    episode_over = False
    episode_steps = []

    while not episode_over:
        with torch.no_grad():
            state = torch.tensor(observation)
            q_values = q_network(state)
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            action = q_values.argmax().item()

        next_observation, reward, terminated, truncated, info = env.step(action)
        training_reward = reward
        if terminated and reward == 100 and abs(next_observation[0]) > 0.2:
            training_reward = 0.0
        experience = (observation, action, training_reward, next_observation, not terminated)
        memory.append(experience)
        episode_steps.append(experience)

        # learn from a random batch of past experiences
        if len(memory) >= batch_size:
            if len(failure_memory) >= failure_batch_size:
                batch = random.sample(memory, batch_size - failure_batch_size) + random.sample(failure_memory, failure_batch_size)
            else:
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

    if terminated and reward == -100 and epsilon <= 0.05:
        failure_memory.extend(episode_steps)
        print("Crash stored, failure memory size", len(failure_memory))

    epsilon = max(0.05, epsilon * 0.95)
    episode_rewards.append(total_reward)
    recent_rewards = episode_rewards[-100:]
    average_reward = sum(recent_rewards) / len(recent_rewards)
    print("Episode", episode, "epsilon", round(epsilon, 2), "total reward", round(total_reward, 1), "average of last 100", round(average_reward, 1))

    if len(episode_rewards) >= 100 and average_reward > best_average:
        best_average = average_reward
        torch.save(q_network.state_dict(), experiment_name + "_best_model.pt")
        print("New best average, model saved")

    if episode % 50 == 0:
        torch.save(q_network.state_dict(), experiment_name + "_checkpoint_" + str(episode) + ".pt")

env.close()