def calculate_target(reward, next_q_values, episode_over, discount):
    if episode_over:
        return reward
    return reward + discount * max(next_q_values)

print(calculate_target(-0.3, [10, 12, 40, 15], False, 0.99))
print(calculate_target(-100, [0, 0, 0, 0], True, 0.99))