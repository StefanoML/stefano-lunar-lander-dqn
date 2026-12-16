# Lunar Lander with Deep Q-Learning

An agent that learns to land the Lunar Lander (gymnasium `LunarLander-v3`) from scratch, using a Deep Q-Network (DQN) built step by step in PyTorch.

## What to look at

- `final_model.pt`: the trained model handed in (the PyTorch `state_dict` of the network)
- `train_dqn_stable_landed.py`: the training script that produced the final model
- `evaluate_model.py`: plays 100 games with a saved model, with no random actions and no learning, and reports the average score, games with 200+ and landings between the flags
- `watch_model.py`: shows the model playing, with points and the network's predicted final score on screen

## Result

The final model was evaluated 4 times with 100 games each (400 games in total):

|Run | Average | Games with 200+ | Landed between the flags |
|----|---------|-----------------|--------------------------|
| 1  | 274.9   |    100 of 100   |        100 of 100        |
| 2  | 267.1   |    96 of 100    |        94 of 100         |
| 3  | 265.1   |    97 of 100    |        97 of 100         |
| 4  | 273.5   |    100 of 100   |        99 of 100         |
|Total| 270.2  |      98.3%      |          97.5%           |

A random agent averages about -217.

**Definition of success:**

- The environment counts as solved at an average of 200 or more over 100 games.
- The lander should come to rest between the two flags.
- Training should be reliable: started again from scratch, it should succeed again, not only with luck.

The final model meets the first two. For the third, the final training setup was run 3 times from scratch, and all 3 runs produced a model above 200 (see Experiment 6).

## How it works

The network takes the 8 numbers that describe the lander's state and outputs one Q-value per action (4 actions: do nothing, left engine, main engine, right engine). The Q-value is the network's estimate of the total points still to come if it takes that action now. The agent picks the action with the highest Q-value.

The basic DQN:

- **Exploration (epsilon-greedy):** at first the agent picks random actions, then gradually trusts the network more.
- **Experience replay:** every step is stored in a memory, and the network learns from random batches of old steps instead of only the latest one.
- **Target network:** the learning targets come from a copy of the network that's updated only every 1000 steps, so they don't move with every update.

Added for stability:

- **Huber loss:** one very surprising step (for example an unexpected crash) can't pull all the weights at once.
- **Double DQN:** the learning network picks the next action and the target network judges its value. This reduces the overestimation of Q-values.
- **Shrinking learning rate:** big corrections early, ten times smaller corrections at the end, so a good network doesn't drift away from a good solution.
- **Evaluation during training:** every 20 episodes (from episode 100), the network plays 20 test games without random actions, and the best one is saved.

Added to the learning reward (evaluation always uses the original game score):

- **Flag rule:** coming to rest outside the flags gives 0 instead of +100.
- **Landed rule:** firing an engine while both legs touch the ground costs an extra point.

## Settings of the final model

| Setting | Value |
|---|---|
| Network | 8 → 128 → 128 → 4, ReLU |
| Optimizer | Adam, learning rate 0.001 shrinking linearly to 0.0001 |
| Loss | Huber (SmoothL1Loss) |
| Discount | 0.99 |
| Epsilon | 1.0 → 0.05, multiplied by 0.95 per episode |
| Memory size | 50 000 steps |
| Batch size | 64 |
| Target network update | every 1000 steps |
| Training length | 600 episodes |
| Evaluation during training | every 20 episodes from episode 100, 20 games |

## Experiments

Each experiment has its own training script. All results below come from `evaluate_model.py` (100 games, no random actions, no learning), shown as average / games with 200+ / landings between the flags where measured. Evaluating the same model twice can differ by roughly 10-15 points, because each evaluation plays new random games.

### Experiment 1: choosing the model

In the first training run, the model with the best training average (214.9, the average of the last 100 training episodes, at episode 448) scored only 140.5 when evaluated properly. The checkpoint from episode 450 scored 207.6. The training average was misleading: those 100 episodes were played by 100 slightly different versions of the network, with 5% random actions, and picking the highest of hundreds of noisy averages overestimates. From then on, models were chosen by proper evaluation. This model is kept as `model_without_flag_rule.pt`.

### Experiment 2: landing between the flags (`train_dqn.py`)

Watching the first model, I noticed it often scored above 200 while landing far from the flags. In the game's score, the +100 for coming to rest is given anywhere, and the flags only matter through a smaller bonus for being close to the pad's center. I added the flag rule to the learning reward.

|    Model      |     Result      |
|---------------|-----------------|
| No flag rule  | 196.3 / 77 / 52 |
|Flag rule, best| 232.0 / 92 / 80 |

The flag rule improved both the score and the landings between the flags. But the checkpoint at episode 450 had dropped to 183.0 / 72 / 58: the network got worse with more training.

### Experiment 3: a memory for failures (`train_dqn_failure_memory.py`, `train_dqn_failure_memory_refined.py`)

My idea: since the memory fills up with successful landings once the agent is good, it may forget what failure looks like. So crash episodes were also stored in a separate memory that successes can't push out, and part of every batch came from it.

- First version (16 of 64 batch steps, crashes from the start): the result was actually worse, the best checkpoint was 131.3. The memory was full of early, random crashes, and seeing crashes so often made the agent "afraid" to land.
- Refined version (8 of 64, only crashes after exploration ends, smaller memory): run 3 times. Best models: 234.4, 186.9 and 95.3.

Inconclusive: in one run it gave the best model so far, in another the worst. The runs mainly showed that the same code can give very different results.

### Experiment 4: why training is unreliable

The repeated runs showed that DQN training can learn fast, learn slowly, or learn and then fall apart. After testing several runs I could observe that the network learns from its own estimates, so errors spread; taking the maximum of noisy estimates overestimates; rare situations are forgotten; big errors cause big weight changes; and the choice between almost equal actions flips easily.

### Experiment 5: the stable version (`train_dqn_stable.py`)

Starting again from `train_dqn.py`, I added the standard fixes for these causes: Huber loss, Double DQN, a shrinking learning rate and evaluation during training. Trained 600 episodes, 3 runs:

| Run |      Result     |
|-----|-----------------|
|  1  | 243.6 / 87 / 79 |
|  2  | 262.5 / 93 / 93 |
|  3  | 204.9 / 72 / 52 |

All 3 runs passed 200. Since all four fixes were added together, this doesn't show which one helped most.

### Experiment 6: the landed rule (`train_dqn_stable_landed.py`)

Watching the stable models, I noticed that after landing, the agent often kept firing its side engines to move closer to the flags, even when already between them. The game only ends when the lander is completely still, so a perfect landing could go on and on. The cause is that the cost of firing the engines was low and the reward for a perfect landing was higher, so it would only stop trying to fine tune when the waste would have ecceded the reward, so I added the landed rule to the learning reward, after both legs are on the ground, stop moving. 3 runs, run at the same time:

| Run |      Result       |
|-----|-------------------|
|  1  |  262.8 / 88 / 85  |
|  2  | 274.9 / 100 / 100 |
|  3  |  236.4 / 85 / 75  |

The landed rule gave a higher average, a higher worst run and more flag landings than the stable version, and the landings became smooth. Run 2 became `final_model.pt`.

## Other files

- `random_agent.py`, `random_agent_episodes.py`: a random agent, used as the baseline.
- `practice/`: the step-by-step exercises I did while building the DQN.
- The other `.pt` files are models and checkpoints from the experiments, named after their experiment and run.

## How to run

Install the dependencies first with `uv sync`. The project is set up for PyTorch with CUDA on an NVIDIA GPU.

```
uv run python train_dqn_stable_landed.py 1
uv run python evaluate_model.py
uv run python watch_model.py
```

The number after `train_dqn_stable_landed.py` is the run number, used in the names of the saved files.
## Use of AI

I built this project step by step with Claude AI as a helper. It explained concepts in depth (Q-values, exploration, experience replay, the target network, and later the stability fixes), gave me extra exercises, feedback about the code and helped me brainstorming to find better solutions and improvements. `evaluate_model.py` and `watch_model.py` were written by Claude.

The flag rule and the landed rule came from my own observations while watching the agent, and the failure memory was my own idea ( I decided to keep it even though it didn't give a good result, because it was part of the process to get to the final result).


## References

- Mnih et al. (2015), "Human-level control through deep reinforcement learning", Nature. The DQN method: experience replay, target network and error clipping (the idea behind the Huber loss).
- van Hasselt, Guez and Silver (2016), "Deep Reinforcement Learning with Double Q-learning", AAAI. Double DQN.
- Farama Foundation, Gymnasium: the `LunarLander-v3` environment.
