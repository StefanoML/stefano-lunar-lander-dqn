import gymnasium as gym
import torch
from torch import nn

env = gym.make("LunarLander-v3")
episode_rewards = []
for episode in range(5):
    observation, info = env.reset()
    print("Episode: ", episode)
    print("First state:", observation)

    total_reward = 0
    steps = 0
    episode_over = False

    while not episode_over:
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info= env.step(action)
        total_reward = total_reward + reward
        steps = steps +1
        episode_over = terminated or truncated
    print("Steps: ", steps)
    print("Total Reward: ", round(total_reward,1))
    episode_rewards.append(total_reward)

reward_average = sum(episode_rewards)/len(episode_rewards)
print("Average reward: ",round(reward_average, 1))

env.close()