""" This version of the training has improved rules like the lander shouldn't move anymore after landing
That, after observing an issue with it still trying to reach the closest point to the landing pad after touching the floor,
Which will deduct point."""
import gymnasium as gym
import torch
from torch import nn
import random
import copy
from collections import deque
import numpy as np
import sys

def evaluate_without_exploration(network, games):
    evaluation_env = gym.make("LunarLander-v3")
    scores = []
    for game in range(games):
        observation, info = evaluation_env.reset()
        total_reward = 0
        game_over = False
        while not game_over:
            with torch.no_grad():
                action = network(torch.tensor(observation)).argmax().item()
            observation, reward, terminated, truncated, info = evaluation_env.step(action)
            total_reward = total_reward + reward
            game_over = terminated or truncated
        scores.append(total_reward)
    evaluation_env.close()
    return sum(scores) / len(scores)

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
learning_rate_schedule = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.1, total_iters=600)
loss_function = nn.SmoothL1Loss()
discount = 0.99
epsilon = 1.0
memory = deque(maxlen=50000)
batch_size = 64
total_steps = 0
episode_rewards = []
best_evaluation = -1000.0
experiment_name = "landed_rule_run" + sys.argv[1]

env = gym.make("LunarLander-v3")

for episode in range(600):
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
        training_reward = reward
        if terminated and reward == 100 and abs(next_observation[0]) > 0.2:
            training_reward = 0.0
        both_legs_down = observation[6] == 1.0 and observation[7] == 1.0
        if both_legs_down and action != 0:
            training_reward = training_reward - 1.0
        memory.append((observation, action, training_reward, next_observation, not terminated))

        # learn from a random batch of past experiences
        if len(memory) >= batch_size:
            batch = random.sample(memory, batch_size)
            states, actions, rewards, next_states, continued = convert_batch_to_tensors(batch)

            q_values_taken = q_network(states)[torch.arange(batch_size), actions]

            with torch.no_grad():
                next_actions = q_network(next_states).argmax(dim=1)
                next_best = target_network(next_states)[torch.arange(batch_size), next_actions]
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
    learning_rate_schedule.step()
    episode_rewards.append(total_reward)
    recent_rewards = episode_rewards[-100:]
    average_reward = sum(recent_rewards) / len(recent_rewards)
    print("Episode", episode, "epsilon", round(epsilon, 2), "total reward", round(total_reward, 1), "average of last 100", round(average_reward, 1))

    if episode >= 100 and episode % 20 == 0:
        evaluation_score = evaluate_without_exploration(q_network, 20)
        print("Evaluation at episode", episode, "average over 20 games:", round(evaluation_score, 1))
        if evaluation_score > best_evaluation:
            best_evaluation = evaluation_score
            torch.save(q_network.state_dict(), experiment_name + "_best_evaluated.pt")
            print("New best evaluation, model saved")

    if episode % 50 == 0:
        torch.save(q_network.state_dict(), experiment_name + "_checkpoint_" + str(episode) + ".pt")

env.close()