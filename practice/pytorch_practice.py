import torch

# 1

lst = torch.tensor([1.5, 2.5, 3.5])
print(lst.shape)

# 2

inputs = torch.tensor([2, 0.8])
weights = torch.tensor([-0.3, 1.5])
bias = 1
wgsum = (inputs * weights).sum()+bias
print(wgsum)

# 3

predictions = torch.tensor([10.0, 20.0])
targets = torch.tensor([12.0, 17.0])

mse = ((predictions - targets) ** 2).mean()
print(mse)

# 4

q_values = torch.tensor([5.0, -2.0, 12.0, 3.0])
best_action = q_values.argmax().item()
print(best_action)

# 5

import gymnasium as gym

env = gym.make("LunarLander-v3")
observation, info = env.reset(seed=42)

state = torch.tensor(observation)
print(state.shape)    # torch.Size([8])
env.close()