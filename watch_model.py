import gymnasium as gym
import torch
from torch import nn
import pygame

model_file = "landed_rule_run2_best_evaluated.pt"
episodes = 5

q_network = nn.Sequential(
    nn.Linear(8, 128),
    nn.ReLU(),
    nn.Linear(128, 128),
    nn.ReLU(),
    nn.Linear(128, 4),
)
q_network.load_state_dict(torch.load(model_file))

env = gym.make("LunarLander-v3", render_mode="rgb_array")

pygame.init()
screen = pygame.display.set_mode((600, 400))
font = pygame.font.SysFont(None, 26)
clock = pygame.time.Clock()

for episode in range(episodes):
    observation, info = env.reset()
    total_reward = 0
    reward = 0
    episode_over = False

    while not episode_over:
        with torch.no_grad():
            state = torch.tensor(observation)
            q_values = q_network(state)
        action = q_values.argmax().item()
        predicted_final = total_reward + q_values.max().item()

        frame = env.render()
        surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        screen.blit(surface, (0, 0))
        lines = [
            "Episode " + str(episode),
            "Points so far: " + str(round(total_reward, 1)),
            "Last step: " + str(round(reward, 2)),
            "Predicted final score: " + str(round(predicted_final, 1)),
        ]
        for line_number, line in enumerate(lines):
            text = font.render(line, True, (0, 0, 0))
            screen.blit(text, (10, 10 + line_number * 22))
        pygame.display.flip()
        pygame.event.pump()
        clock.tick(50)

        observation, reward, terminated, truncated, info = env.step(action)
        total_reward = total_reward + reward
        episode_over = terminated or truncated

    print("Episode", episode, "final score", round(total_reward, 1))

env.close()
pygame.quit()