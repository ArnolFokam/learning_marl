import numpy as np
from games.base import MultiAgentEnv


class LevelBasedForaging(MultiAgentEnv):
    """
    Level-Based Foraging (LBF) Multi-Agent Cooperative Environment.

    Rules:
    - N agents navigate a discrete grid to collect M food items.
    - Each agent i has a level L_i in {1, ..., max_agent_level}.
    - Each food k has a level F_k in {1, ..., sum(L_i)}.
    - An agent collects food by taking the LOAD action while adjacent to it.
    - Food k is collected at time t if:
          sum(L_i for i in loading_agents adjacent to k) >= F_k
    - Reward for collecting food k:
          r_k = F_k / sum(F_j for all j)   (normalised, sums to 1 over episode)
    - In cooperative mode all agents share the same reward.
      In non-cooperative mode only agents that loaded get the reward.

    Observation (per agent, partial observability):
    - Local window of (2*sight+1)^2 cells centred on the agent.
    - Two channels, flattened: agent_levels (0 if empty), food_levels (0 if empty).
    - Self level appended as the last element.
    - All values normalised to [0, 1].

    Actions:
        0  STAY   no movement
        1  UP     row - 1
        2  DOWN   row + 1
        3  LEFT   col - 1
        4  RIGHT  col + 1
        5  LOAD   attempt to collect adjacent food

    Reference:
        Christianos et al., "Shared Experience Actor-Critic for Multi-Agent
        Reinforcement Learning", NeurIPS 2020.
    """

    STAY  = 0
    UP    = 1
    DOWN  = 2
    LEFT  = 3
    RIGHT = 4
    LOAD  = 5
    N_ACTIONS = 6

    _MOVE_DELTA = {
        STAY:  (0,  0),
        UP:    (-1, 0),
        DOWN:  (1,  0),
        LEFT:  (0, -1),
        RIGHT: (0,  1),
    }

    def __init__(
        self,
        grid_size: int = 8,
        n_agents: int = 2,
        n_food: int = 2,
        max_agent_level: int = 2,
        sight: int = 2,
        max_steps: int = 50,
        cooperative: bool = True,
    ):
        assert grid_size >= 5,         "grid_size must be >= 5"
        assert n_agents >= 1,          "need at least 1 agent"
        assert n_food >= 1,            "need at least 1 food item"
        assert sight >= 1,             "sight must be >= 1"
        assert n_agents + n_food <= grid_size ** 2, "too many entities for grid"

        self.grid_size       = grid_size
        self.n_agents        = n_agents
        self.n_food          = n_food
        self.max_agent_level = max_agent_level
        self.sight           = sight
        self.max_steps       = max_steps
        self.cooperative     = cooperative

        window = 2 * sight + 1
        # channels: agent_levels + food_levels, then self_level
        self.obs_size = window * window * 2 + 1

        # Will be populated by reset()
        self.agent_pos    = None   # (n_agents, 2) int array [row, col]
        self.agent_levels = None   # (n_agents,)   int array
        self.food_pos     = None   # (n_food, 2)   int array [row, col]
        self.food_levels  = None   # (n_food,)      int array
        self.food_active  = None   # (n_food,)      bool array
        self.t            = 0
        self.done         = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> list[np.ndarray]:
        """
        Reset the environment.

        Returns
        -------
        observations : list of n_agents float32 arrays, each of shape (obs_size,)
        """
        self.t    = 0
        self.done = False

        # Agent levels in {1, ..., max_agent_level}
        self.agent_levels = np.random.randint(
            1, self.max_agent_level + 1, size=self.n_agents
        )

        # Unique random positions for agents and food
        flat_indices = np.random.choice(
            self.grid_size ** 2,
            size=self.n_agents + self.n_food,
            replace=False,
        )
        rows, cols = np.divmod(flat_indices, self.grid_size)
        positions  = np.stack([rows, cols], axis=1)

        self.agent_pos = positions[: self.n_agents].copy()
        self.food_pos  = positions[self.n_agents :].copy()

        # Food levels in {1, ..., sum of agent levels} so collection is possible
        max_food_level = int(self.agent_levels.sum())
        self.food_levels = np.random.randint(1, max_food_level + 1, size=self.n_food)
        self.food_active = np.ones(self.n_food, dtype=bool)

        return self._get_observations()

    def step(
        self, actions: list[int] | np.ndarray
    ) -> tuple[list[np.ndarray], list[float], bool, dict]:
        """
        Advance the environment by one time step.

        Parameters
        ----------
        actions : sequence of length n_agents, each in {0, ..., 5}

        Returns
        -------
        observations : list of n_agents float32 arrays
        rewards      : list of n_agents floats
        done         : bool
        info         : dict with diagnostic information
        """
        assert not self.done, "call reset() before stepping a finished episode"
        assert len(actions) == self.n_agents

        actions = np.asarray(actions, dtype=int)
        rewards = np.zeros(self.n_agents, dtype=float)

        self._apply_moves(actions)
        collected = self._apply_loads(actions, rewards)

        self.t += 1
        self.done = (not self.food_active.any()) or (self.t >= self.max_steps)

        info = {
            "step":            self.t,
            "food_remaining":  int(self.food_active.sum()),
            "food_collected":  collected,
        }

        return self._get_observations(), rewards.tolist(), self.done, info

    def render(self) -> None:
        """Print an ASCII grid of the current state."""
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]

        for k in range(self.n_food):
            if self.food_active[k]:
                r, c = self.food_pos[k]
                grid[r][c] = str(self.food_levels[k])

        for i in range(self.n_agents):
            r, c = self.agent_pos[i]
            grid[r][c] = chr(ord("A") + i)

        remaining = self.food_active.sum()
        print(f"\nStep {self.t:3d} | Food remaining: {remaining}/{self.n_food}")
        print("+" + "-" * self.grid_size + "+")
        for row in grid:
            print("|" + "".join(row) + "|")
        print("+" + "-" * self.grid_size + "+")

        for i in range(self.n_agents):
            r, c = self.agent_pos[i]
            print(f"  {chr(ord('A') + i)}: pos=({r},{c})  level={self.agent_levels[i]}")
        for k in range(self.n_food):
            r, c = self.food_pos[k]
            status = "active" if self.food_active[k] else "collected"
            print(f"  Food {k}: pos=({r},{c})  level={self.food_levels[k]}  [{status}]")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_moves(self, actions: np.ndarray) -> None:
        """
        Move agents simultaneously.

        Conflict resolution: if two or more agents propose the same cell,
        none of them move (they all stay in place).
        """
        proposed = self.agent_pos.copy()

        for i, a in enumerate(actions):
            if a not in self._MOVE_DELTA:
                continue  # LOAD action — no movement
            dr, dc = self._MOVE_DELTA[a]
            r, c = self.agent_pos[i]
            nr = int(np.clip(r + dr, 0, self.grid_size - 1))
            nc = int(np.clip(c + dc, 0, self.grid_size - 1))
            proposed[i] = [nr, nc]

        # Detect cells that two or more agents proposed
        _, inverse, counts = np.unique(
            proposed, axis=0, return_inverse=True, return_counts=True
        )
        contested = counts[inverse] > 1  # shape (n_agents,)

        # Agents involved in a conflict stay put
        for i in range(self.n_agents):
            if not contested[i]:
                self.agent_pos[i] = proposed[i]

    def _apply_loads(self, actions: np.ndarray, rewards: np.ndarray) -> int:
        """
        Attempt to collect food for every LOAD action.

        Returns the number of food items collected this step.
        """
        loading_mask = actions == self.LOAD
        total_food_level = float(self.food_levels.sum())
        collected = 0

        for k in range(self.n_food):
            if not self.food_active[k]:
                continue

            fr, fc = self.food_pos[k]

            # Agents adjacent (Manhattan dist <= 1) that are LOADing
            loading_agents = [
                i for i in range(self.n_agents)
                if loading_mask[i]
                and abs(int(self.agent_pos[i, 0]) - fr)
                   + abs(int(self.agent_pos[i, 1]) - fc) <= 1
            ]

            if not loading_agents:
                continue

            combined = sum(int(self.agent_levels[i]) for i in loading_agents)
            if combined >= int(self.food_levels[k]):
                self.food_active[k] = False
                collected += 1

                food_reward = self.food_levels[k] / total_food_level
                if self.cooperative:
                    rewards += food_reward
                else:
                    for i in loading_agents:
                        rewards[i] += food_reward

        return collected

    def _get_observations(self) -> list[np.ndarray]:
        return [self._observe(i) for i in range(self.n_agents)]

    def _observe(self, agent_idx: int) -> np.ndarray:
        """
        Build the local observation for agent `agent_idx`.

        The window is (2*sight+1) x (2*sight+1) centred on the agent.
        Cells outside the grid boundary are left as zero (unknown/wall).
        Both channels are normalised by max_agent_level.
        """
        sight  = self.sight
        window = 2 * sight + 1
        agent_ch = np.zeros((window, window), dtype=np.float32)
        food_ch  = np.zeros((window, window), dtype=np.float32)

        ar, ac = self.agent_pos[agent_idx]

        for j in range(self.n_agents):
            r, c = self.agent_pos[j]
            dr, dc = int(r) - int(ar), int(c) - int(ac)
            if abs(dr) <= sight and abs(dc) <= sight:
                agent_ch[dr + sight, dc + sight] = (
                    self.agent_levels[j] / self.max_agent_level
                )

        for k in range(self.n_food):
            if not self.food_active[k]:
                continue
            r, c = self.food_pos[k]
            dr, dc = int(r) - int(ar), int(c) - int(ac)
            if abs(dr) <= sight and abs(dc) <= sight:
                max_food = float(self.food_levels.max())
                food_ch[dr + sight, dc + sight] = self.food_levels[k] / max_food

        self_level = self.agent_levels[agent_idx] / self.max_agent_level
        return np.concatenate(
            [agent_ch.ravel(), food_ch.ravel(), [self_level]], dtype=np.float32
        )
