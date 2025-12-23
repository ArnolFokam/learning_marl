import numpy as np
from grid_world import GridWorldMDP
from q_learning import QLearningAgent
from sarsa_learning import SarsaAgent

if __name__ == "__main__":
    np.random.seed(42)

    # Create environment
    env = GridWorldMDP(size=10)

    # Create agents
    q_learning_agent = QLearningAgent(env)
    sarsa_agent = SarsaAgent(env)

    
