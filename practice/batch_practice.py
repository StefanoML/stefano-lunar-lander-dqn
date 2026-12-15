import torch

q_values = torch.tensor([[2.0, -1.0, 3.0, 0.5],
                         [0.0, 6.0, 1.0, 2.0]])
actions = torch.tensor([3, 1])
rewards = torch.tensor([-0.3, 100.0])
continued = torch.tensor([1.0, 0.0])
next_best = torch.tensor([50.0, 30.0])

print(torch.arange(2))
print(q_values[torch.arange(2), actions])

print(q_values.max(dim=1).values)
targets = rewards + 0.99 * next_best * continued
print(targets)