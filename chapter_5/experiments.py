"""
Chapter 5 experiments: Level-Based Foraging (LBF).

Runs a random-policy episode of the LBF environment and renders each step.
Demonstrates:
  - Environment setup and configuration
  - Partial observations per agent
  - Cooperative food collection with level requirements
  - ASCII grid rendering

Run from the project root:
    python -m chapter_5.experiments
"""

import numpy as np
from games.level_based_foraging import LevelBasedForaging


if __name__ == "__main__":
    np.random.seed(42)

    env = LevelBasedForaging(
        grid_size=8,
        n_agents=2,
        n_food=3,
        max_agent_level=2,
        sight=2,
        max_steps=20,
        cooperative=True,
    )

    obs = env.reset()
    env.render()

    print(f"\nObservation size : {env.obs_size}")
    print(f"Agent levels     : {env.agent_levels}")
    print(f"Food levels      : {env.food_levels}")

    total_rewards = np.zeros(env.n_agents)
    for step in range(env.max_steps):
        # Random policy: all agents act randomly
        actions = np.random.randint(0, env.N_ACTIONS, size=env.n_agents)
        obs, rewards, done, info = env.step(actions)
        total_rewards += rewards

        if done:
            env.render()
            print(f"\nEpisode finished in {info['step']} steps")
            print(f"Total rewards: {total_rewards}")
            break
    else:
        env.render()
        print(f"\nMax steps reached. Total rewards: {total_rewards}")
