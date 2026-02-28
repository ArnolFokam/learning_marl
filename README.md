# Learning MARL

**Multi-Agent Reinforcement Learning from the ground up.**

A clean, chapter-by-chapter implementation of MARL algorithms — from single-agent MDPs and Bellman equations all the way to cooperative multi-agent environments. Every algorithm is implemented from scratch in pure NumPy, without deep-learning or RL frameworks, so the math is always visible.

---

## Project Structure

```
learning_marl/
│
├── environments/               # Reusable MDP environments
│   ├── grid_world.py           #   GridWorldMDP  – deterministic 4×4 grid
│   └── mars_rover.py           #   MarsRoverMDP  – stochastic 6-state rover
│
├── games/                      # Multi-agent game environments
│   ├── rock_paper_scissors.py  #   RockPaperScissorsNFG – N-player normal-form game
│   └── level_based_foraging.py #   LevelBasedForaging   – cooperative grid world
│
├── algorithms/                 # Reusable RL algorithms
│   ├── dynamic_programming.py  #   BellmanEquationsDP – exact policy iteration
│   ├── q_learning.py           #   QLearningAgent     – off-policy TD control
│   └── sarsa.py                #   SarsaAgent         – on-policy TD control
│
├── solvers/                    # Mathematical optimization tools
│   └── minimax.py              #   solve_minimax – Nash equilibrium via LP
│
├── chapter_2/                  # Single-Agent RL Fundamentals
│   └── experiments.py          #   Reproduces Figure 2.4 learning curves
│
├── chapter_4/                  # Game Theory & Normal-Form Games
│   └── experiments.py          #   Minimax strategy computation
│
└── chapter_5/                  # Multi-Agent Cooperation
    └── experiments.py          #   Level-Based Foraging demo
```

Shared building blocks live at the top level (`environments/`, `games/`, `algorithms/`, `solvers/`). Chapter folders contain only the experiment scripts that are specific to that chapter.

---

## Quick Start

**Requirements**: Python 3.10+, NumPy, SciPy, Matplotlib

```bash
git clone <repo-url>
cd learning_marl
pip install numpy scipy matplotlib
```

Run any chapter's experiments from the project root:

```bash
# Chapter 2 – reproduce Figure 2.4 (takes ~2 min, 100 seeds)
python -m chapter_2.experiments

# Chapter 4 – minimax Nash equilibrium for Rock-Paper-Scissors
python -m chapter_4.experiments

# Chapter 5 – Level-Based Foraging with a random policy
python -m chapter_5.experiments
```

Use the shared packages directly in your own scripts:

```python
from environments import MarsRoverMDP
from algorithms import QLearningAgent

env = MarsRoverMDP()
agent = QLearningAgent(env, alpha=0.1)
returns, lengths = agent.learn(num_timesteps=500)
```

---

## Chapter 2 – Single-Agent Reinforcement Learning

### Environments

| Environment | States | Actions | Dynamics |
|---|---|---|---|
| `GridWorldMDP` | 16 (4×4 grid) | 4 (Up/Down/Left/Right) | Deterministic |
| `MarsRoverMDP` | 6 (START → BASE/DESTROYED/IMMOBILE) | 2 (Left/Right) | Stochastic |

The **Mars Rover** is the main testbed. The rover starts at `START` and must navigate to `BASE` (+10 reward) while avoiding `DESTROYED` (−10) and `IMMOBILE` (−3). Going left is safe but slow; going right is fast but risky.

```
START  →(p=0.9)→  SITE_A  →(p=0.8)→  SITE_B  →  BASE (+10)
  │                  │
  └→(p=0.1)→ IMMOBILE (-3)
  └→(p=0.5)→ DESTROYED (-10)
```

### Algorithms

#### Dynamic Programming — `BellmanEquationsDP`

Solves the MDP exactly using **Policy Iteration**:

```
Policy Evaluation:
  V(s) ← Σ_a π(a|s) Σ_{s'} p(s'|s,a) [r(s,a,s') + γ V(s')]

Policy Improvement:
  π'(s) = argmax_a Σ_{s'} p(s'|s,a) [r(s,a,s') + γ V(s')]
```

Requires full knowledge of the transition model `p(s'|s,a)`.

#### Q-Learning — `QLearningAgent`

**Off-policy** TD control. Learns the optimal Q-function without a model:

```
Q(s,a) ← Q(s,a) + α [ r + γ max_a' Q(s',a') − Q(s,a) ]
```

The `max` in the target means it always bootstraps off the *greedy* action, regardless of what was actually taken. This makes it off-policy and can learn an optimal policy even while exploring.

#### SARSA — `SarsaAgent`

**On-policy** TD control. Uses the *actual* next action in the update:

```
Q(s,a) ← Q(s,a) + α [ r + γ Q(s',a') − Q(s,a) ]
```

Because `a'` is sampled from the current (exploratory) policy, SARSA learns a conservative policy that accounts for exploration risk.

### Q-Learning vs SARSA: The Key Difference

| Property | Q-Learning | SARSA |
|---|---|---|
| Policy type | Off-policy | On-policy |
| Target | `max_a' Q(s',a')` | `Q(s', a')` where `a' ~ π` |
| Behaviour | Converges to optimal `Q*` | Converges to `Q_π` for current `π` |
| Risk sensitivity | Ignores exploration risk | Penalises risky actions during exploration |

On the Mars Rover, Q-Learning discovers the risky right-side path faster, while SARSA learns a safer left-side policy during training.

### Experiments — Figure 2.4

```bash
python -m chapter_2.experiments
```

Generates 5 plots in `chapter_2/figures/`:

| Plot | What it shows |
|---|---|
| (a) Returns | SARSA vs Q-Learning evaluation returns over time |
| (b) Episode length | SARSA vs Q-Learning average episode lengths |
| (c) Learning rate α | Q-Learning sensitivity to step size |
| (d) Exploration ε | Q-Learning under different ε schedules |
| (e) Constant ε | SARSA with fixed exploration vs Q-Learning baseline |

Each experiment runs **100 independent seeds** and plots mean ± std.

---

## Chapter 4 – Game Theory & Normal-Form Games

### Rock-Paper-Scissors — `RockPaperScissorsNFG`

A single-shot **N-player normal-form game**. Each player simultaneously chooses Rock (0), Paper (1), or Scissors (2).

**Payoff matrix** (Player 0's perspective, 2-player case):

```
           Rock   Paper  Scissors
Rock         0      -1       +1
Paper       +1       0       -1
Scissors    -1      +1        0
```

The game generalises cleanly to `n_players > 2` — each player's reward is the sum of pairwise outcomes against all opponents.

### Minimax & Nash Equilibrium — `solve_minimax`

For zero-sum games, the **minimax theorem** guarantees that every player has an optimal mixed strategy. We find it by solving a Linear Program:

```
maximise   v
subject to
  Σ_i U[i,j] · p[i] ≥ v   for all j     ← worst-case guarantee
  Σ_i p[i] = 1                           ← valid probability distribution
  p[i] ≥ 0
```

**Result for RPS**: The unique Nash equilibrium is `p* = (1/3, 1/3, 1/3)` with game value `v* = 0`. No deterministic strategy can do better against an optimal opponent.

```bash
python -m chapter_4.experiments
```

---

## Chapter 5 – Multi-Agent Cooperation

### Level-Based Foraging — `LevelBasedForaging`

A benchmark cooperative environment from [Christianos et al., NeurIPS 2020].

**Setup**:
- `n_agents` agents navigate an `grid_size × grid_size` discrete grid
- `n_food` food items are scattered on the grid
- Each agent `i` has a level `L_i ∈ {1, …, max_agent_level}`
- Each food `k` has a level `F_k ∈ {1, …, Σ L_i}`

**Collection rule** — food `k` is collected when:
```
Σ_{i ∈ loading_agents adjacent to k} L_i  ≥  F_k
```

High-level food requires *cooperation*: multiple agents must load simultaneously.

**Reward**:
```
r_k = F_k / Σ_j F_j     (normalised, episode sums to 1)
```

In `cooperative=True` mode all agents share the reward. In `cooperative=False` only the loading agents receive it.

**Partial observability**: each agent observes a `(2·sight+1)²` local window with two channels (agent levels, food levels), normalised to `[0,1]`.

**Actions**: `STAY(0)`, `UP(1)`, `DOWN(2)`, `LEFT(3)`, `RIGHT(4)`, `LOAD(5)`

**Conflict resolution**: if two agents move to the same cell, neither moves.

```bash
python -m chapter_5.experiments
```

Sample ASCII render:
```
Step   5 | Food remaining: 2/3
+--------+
|......1.|
|..A.....|
|......B.|
|.......2|
+--------+
  A: pos=(2,2)  level=1
  B: pos=(2,6)  level=2
  Food 0: pos=(0,6)  level=1  [active]
  Food 1: pos=(3,7)  level=2  [active]
  Food 2: pos=(0,3)  level=1  [collected]
```

---

## Core Concepts at a Glance

### Markov Decision Process (MDP)

| Symbol | Name | Description |
|---|---|---|
| `S` | State space | Set of all possible states |
| `A` | Action space | Set of all possible actions |
| `p(s'\|s,a)` | Transition model | Probability of reaching `s'` from `s` via `a` |
| `r(s,a,s')` | Reward function | Immediate reward for a transition |
| `γ` | Discount factor | Trade-off between immediate and future rewards |
| `π(a\|s)` | Policy | Action selection probabilities |
| `V(s)` | Value function | Expected discounted return from `s` under `π` |
| `Q(s,a)` | Action-value function | Expected discounted return after taking `a` in `s` |

### Multi-Agent Extensions

| Concept | Single-Agent | Multi-Agent |
|---|---|---|
| Action | `a ∈ A` | Joint action `(a_1, …, a_n)` |
| Reward | `r(s,a,s')` | Per-agent `r_i(s, a, s')` |
| Policy | `π(a\|s)` | Per-agent `π_i(a_i\|s)` |
| Equilibrium | Optimal policy `π*` | Nash equilibrium `(π_1*, …, π_n*)` |

---

## Codebase Design Principles

1. **Separation of concerns** — environments know nothing about algorithms; algorithms receive any env that exposes `(n_s, n_a, terminals, initial_state, step)`.
2. **Shared vs. chapter-specific** — reusable components live in top-level packages; only experiment scripts live inside chapter folders.
3. **NumPy only** — no frameworks, no magic. Every update rule is a single visible line of code.
4. **Reproducibility** — all experiments accept a list of integer seeds and report mean ± std across runs.
5. **Minimal abstraction** — three similar lines of code beat a premature abstraction.

---

## Running Order

```
chapter_2  →  single-agent RL foundations
chapter_4  →  game theory & Nash equilibrium
chapter_5  →  cooperative multi-agent environments
```

Each chapter builds on the previous. Start at Chapter 2 if you are new to RL.
