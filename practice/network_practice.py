"""import torch
from torch import nn
import gymnasium as gym

# 2

layer = nn.Linear(3,5)
print(layer.weight.shape) 
print(layer.bias.shape)     


q_network = nn.Sequential(
    nn.Linear(8, 32),
    nn.ReLU(),
    nn.Linear(32, 4),
)
print(q_network)

total = 0
for parameter in q_network.parameters():
    total = total + parameter.numel()
print(total)

# 3 

env = gym.make("LunarLander-v3")
observation, info = env.reset(seed=42)
state = torch.tensor(observation)
"""
from collections import deque
import random

memory = deque(maxlen=5)
for step in range(7):
    memory.append((step, step % 4, step * 10.0))
sample = random.sample(memory,3)
print(sample)
sample_pick = sample[2]
state, action, reward = sample_pick
print(reward)
