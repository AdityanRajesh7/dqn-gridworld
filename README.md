# 🧠 Deep Q-Learning — Grid World

> A Deep Q-Network (DQN) implemented **from scratch** in ~300 lines of vanilla JavaScript. No PyTorch. No TensorFlow. No magic — just math, matrices, and a grid.

**[Open the demo →](./dqn_demo.html)**

---

## What This Is

An agent (🟦) lives on a 6×6 grid. It needs to reach the goal (🎯) while avoiding walls (🧱). It doesn't know the rules. It learns entirely through trial and error — using a neural network to predict which action will lead to the most reward.

That's DQN.

---

## Table of Contents

1. [Background: What is Reinforcement Learning?](#1-background)
2. [Q-Learning — The Core Idea](#2-q-learning)
3. [From Q-Tables to Deep Q-Networks](#3-from-q-tables-to-dqn)
4. [The DQN Algorithm](#4-the-dqn-algorithm)
5. [Key Concepts in This Code](#5-key-concepts)
6. [The Neural Network](#6-the-neural-network)
7. [Backpropagation by Hand](#7-backpropagation-by-hand)
8. [Hyperparameters Guide](#8-hyperparameters)
9. [Experiments to Try](#9-experiments)
10. [Further Reading](#10-further-reading)

---

## 1. Background

**Reinforcement Learning (RL)** is the study of agents that learn by interacting with an environment.

The loop looks like this:

```
Agent --> takes Action --> Environment changes --> Agent gets State + Reward --> repeat
```

The agent's goal: **maximize cumulative reward over time.**

Unlike supervised learning (where you have labelled examples), RL agents generate their own training data by exploring. Early on, they do dumb things. Gradually, they learn what works.

---

## 2. Q-Learning

**Q-Learning** is a classical RL algorithm. The core idea is to learn a function:

```
Q(state, action) → expected future reward
```

Once you know Q well, acting is easy: in any state, just pick the action with the highest Q-value.

### The Bellman Equation

Q-values are updated using the **Bellman equation**:

```
Q(s, a) ← Q(s, a) + α · [r + γ · max Q(s', a') − Q(s, a)]
```

Where:
- `α` (alpha) = learning rate — how fast to update
- `r` = reward just received
- `γ` (gamma) = discount factor — how much we value future vs. immediate reward
- `s'` = next state
- `max Q(s', a')` = the best Q-value available from the next state

**Intuition:** "The value of this action should equal the reward I got, plus the best possible future value from where I ended up."

### The Problem with Q-Tables

Classical Q-learning stores Q-values in a table: one row per state, one column per action.

That's fine for a 6×6 grid (36 states × 4 actions = 144 values). But for real problems — images, continuous sensors — the state space is astronomical. You can't store a table.

---

## 3. From Q-Tables to DQN

Instead of a table, use a **neural network** to *approximate* Q(s, a).

```
Input: state  →  [Neural Network]  →  Output: Q-values for all actions
```

Now the network learns to predict Q-values from raw state input. This is the key insight behind **Deep Q-Networks** (DQN), introduced by DeepMind in 2013 (the Atari paper).

This demo uses a one-hot encoded state (a 36-element vector with a `1` at the agent's position) as input. In practice, you'd feed in raw pixels or sensor readings.

---

## 4. The DQN Algorithm

```
Initialize replay buffer B
Initialize network with random weights

For each episode:
  Reset environment → get initial state s

  For each step:
    With probability ε:  pick a random action  (exploration)
    Otherwise:           pick argmax Q(s, a)   (exploitation)

    Take action a → get reward r, next state s'
    Store (s, a, r, s', done) in B

    Sample random mini-batch from B
    For each sample:
      if done:  target = r
      else:     target = r + γ · max Q(s', a')
      
      Update network: minimize (Q(s, a) − target)²

    s ← s'

  Decay ε
```

### Why These Tricks?

DQN introduced two key ideas that make training stable:

**1. Experience Replay**  
Instead of learning from each step immediately (which is highly correlated and unstable), transitions are stored in a **replay buffer** and sampled randomly later. This breaks temporal correlations and reuses data efficiently.

**2. Epsilon-Greedy Exploration**  
Early in training, the agent explores randomly (`ε = 1.0`). As it learns, `ε` decays. This balances exploration (trying new things) vs. exploitation (using what it knows).

This demo implements both. A full DQN also uses a separate **target network** (a frozen copy updated periodically) — not implemented here for simplicity.

---

## 5. Key Concepts

### The Environment

```
[ 0][ 1][ 2][ 3][ 4][ 5]
[ 6][🧱][🧱][ 9][10][11]
[12][🧱][14][15][16][17]
[18][19][🧱][🧱][22][23]
[24][25][🧱][27][28][29]
[30][31][32][33][34][🎯]
```

Walls: `{7, 8, 13, 19, 20, 26}`  
Goal: state `35` (bottom-right)  
Start: state `0` (top-left)

**Rewards:**
- Reaching goal: `+10`
- Each step: `−0.05` (encourages efficiency)
- Hitting a wall: `−1` (discouraged, but not fatal)

### The Replay Buffer

```javascript
class ReplayBuffer {
  constructor(cap = 2000) { ... }
  push(transition) { ... }   // add (s, a, r, s', done)
  sample(n) { ... }          // random mini-batch of n
}
```

Buffer capacity is 2000. Once full, oldest transitions are dropped. Sampling is uniform random.

### The Agent State

State is represented as a **one-hot vector** of length 36:

```
State 5 → [0, 0, 0, 0, 0, 1, 0, ..., 0]
```

This is a simple but effective encoding for small discrete state spaces.

---

## 6. The Neural Network

The network is a **3-layer fully-connected MLP**:

```
Input (36)  →  Hidden 1 (64, ReLU)  →  Hidden 2 (32, ReLU)  →  Output (4)
```

Output is 4 Q-values, one per action: `[up, down, left, right]`

### Weight Initialization

Weights are sampled from `Uniform(−0.5, 0.5)`. Biases are initialized to `0`.

```javascript
mat(r, c) { return Array.from({length:r}, () => Array.from({length:c}, randn)); }
```

### Forward Pass

```
z1 = ReLU(W1 · x  + b1)   // shape: (64,)
z2 = ReLU(W2 · z1 + b2)   // shape: (32,)
q  =      W3 · z2 + b3    // shape: (4,)  ← no activation on output
```

---

## 7. Backpropagation by Hand

This demo implements backprop manually — no autograd. Here's the math:

### Loss

Only the Q-value for the taken action `a` is trained:

```
L = (Q(s, a) − target)²
```

### Gradients

```
∂L/∂q[a]  = 2 · (q[a] − target)    ← only action a gets gradient
∂L/∂q[i≠a] = 0

∂L/∂W3[i][j] = ∂L/∂q[i] · z2[j]
∂L/∂b3[i]   = ∂L/∂q[i]

∂L/∂z2[j]   = Σᵢ ∂L/∂q[i] · W3[i][j]   ← backprop through W3
∂L/∂z2[j]  *= ReLU'(z2[j])               ← through ReLU
```

...and so on for W2/b2 and W1/b1.

### Update Rule (SGD)

```
W ← W − α · ∂L/∂W
b ← b − α · ∂L/∂b
```

This is standard **stochastic gradient descent**. No momentum, no Adam — kept simple intentionally.

---

## 8. Hyperparameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| **Learning Rate (α)** | 0.001 | Higher → faster but unstable. Lower → slow but steady. |
| **Discount (γ)** | 0.95 | Near 1 → values long-term reward. Near 0 → greedy/short-sighted. |
| **Epsilon Decay** | 0.995 | Slower decay → more exploration. Faster → exploits sooner. |
| **Speed** | 40ms | Just visualization speed, doesn't affect learning. |

### Tips
- If the agent never wins: try lowering epsilon decay (more exploration)
- If training is unstable: try lowering learning rate
- If the agent learns slowly: try raising learning rate slightly
- Watch the reward chart — a rising trend means learning is happening

---

## 9. Experiments to Try

These are ordered roughly by difficulty:

**Beginner**
- [ ] Change the wall positions and see how learning changes
- [ ] Move the goal to a different corner
- [ ] Increase the step penalty from −0.05 to −1. What happens?

**Intermediate**
- [ ] Add a second goal with a different reward value — does the agent find the better one?
- [ ] Implement a **target network**: freeze a copy of the weights and sync it every N episodes
- [ ] Log and plot the epsilon curve alongside the reward curve

**Advanced**
- [ ] Increase the grid to 10×10 — what breaks?
- [ ] Replace one-hot encoding with `[row/6, col/6]` (normalized coordinates). Does it still learn?
- [ ] Implement **Double DQN**: use the online network to *select* the action, the target network to *evaluate* it
- [ ] Add **Prioritized Experience Replay**: sample transitions with higher TD-error more often

---

## 10. Further Reading

- [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602) — the original DQN paper (Mnih et al., 2013)
- [Human-level control through deep reinforcement learning](https://www.nature.com/articles/nature14236) — the Nature DQN paper (2015)
- [Spinning Up in Deep RL](https://spinningup.openai.com/) — OpenAI's practical introduction
- [Sutton & Barto — RL: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) — the textbook (free online)
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) — when you're ready to go deeper

---

## Project Structure

```
dqn-gridworld/
├── README.md          ← you are here
├── dqn_demo.html      ← the full demo (open in any browser)
└── CONCEPTS.md        ← deeper explanations of specific code sections
```

---

## Running It

No build step. No dependencies. Just open `dqn_demo.html` in a browser.

```bash
# Clone and open
git clone https://github.com/AdityanRajesh7/dqn-gridworld.git
cd dqn-gridworld
open dqn_demo.html     # macOS
# or: xdg-open dqn_demo.html  (Linux)
# or just drag the file into Chrome/Firefox
```

---

*Built to understand DQN from the ground up. Every weight update is visible in the source.*
