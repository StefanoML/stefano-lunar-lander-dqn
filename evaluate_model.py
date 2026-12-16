import gymnasium as gym
import torch
from torch import nn

def evaluate_model(model_file, episodes):
    q_network = nn.Sequential(
        nn.Linear(8, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 4),
    )
    q_network.load_state_dict(torch.load(model_file))

    env = gym.make("LunarLander-v3")
    episode_rewards = []
    landings_between_flags = 0

    for episode in range(episodes):
        observation, info = env.reset()
        total_reward = 0
        episode_over = False

        while not episode_over:
            with torch.no_grad():
                state = torch.tensor(observation)
                action = q_network(state).argmax().item()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward = total_reward + reward
            episode_over = terminated or truncated

        episode_rewards.append(total_reward)
        if terminated and reward == 100 and abs(observation[0]) <= 0.2:
            landings_between_flags = landings_between_flags + 1

    env.close()

    successes = 0
    for score in episode_rewards:
        if score >= 200:
            successes = successes + 1

    average_reward = sum(episode_rewards) / len(episode_rewards)
    print(model_file, "| average", round(average_reward, 1), "| 200 or more:", successes, "of", episodes, "| landed between flags:", landings_between_flags, "of", episodes)

model_files = ["failure_memory_refined_3_checkpoint_300.pt", "failure_memory_refined_3_checkpoint_350.pt", "failure_memory_refined_3_checkpoint_400.pt", "failure_memory_refined_3_checkpoint_450.pt"]
for model_file in model_files:
    evaluate_model(model_file, 100)