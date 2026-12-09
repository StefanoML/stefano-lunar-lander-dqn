import torch
from torch import nn

model = nn.Linear(1, 1)          # 1 input (enemies) -> 1 output (seconds)

inputs = torch.tensor([[2.0], [4.0], [6.0]])
targets = torch.tensor([[10.0], [20.0], [30.0]])

loss_function = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(2000):
    predictions = model(inputs)                       # 1. predict
    loss = loss_function(predictions, targets)        # 2. measure how wrong

    optimizer.zero_grad()                             # 3. clear old slopes
    loss.backward()                                   # 4. calculate new slopes
    optimizer.step()                                  # 5. adjust the weights

    if step % 500 == 0:
        print("Step", step, "loss", round(loss.item(), 4))

print("Weight:", model.weight.item())
print("Bias:", model.bias.item())


model2 = nn.Linear(1, 1)

inputs = torch.tensor([[1.0], [2.0], [3.0]])
targets = torch.tensor([[3.0], [6.0], [9.0]])

loss_function = nn.MSELoss()
optimizer = torch.optim.SGD(model2.parameters(), lr=0.01)

for step in range(2000):
    predictions = model2(inputs)
    loss = loss_function(predictions, targets)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 500 == 0:
        print("Step", step, "loss", round(loss.item(), 4))

print("Weight2:", model2.weight.item())
print("Bias2:", model2.bias.item())