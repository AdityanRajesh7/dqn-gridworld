# CONCEPTS.md — Code Deep Dive

Companion to the README. This file walks through specific parts of `dqn_demo.html` in detail.

---

## The Environment (`step` function)

```javascript
function step(state, action) {
  let [r, c] = stateToPos(state);
  const [dr, dc] = ACTIONS[action];
  let nr = Math.max(0, Math.min(GRID_H-1, r+dr));
  let nc = Math.max(0, Math.min(GRID_W-1, c+dc));
  const ns = posToState(nr, nc);
  if (WALLS.has(ns)) { nr = r; nc = c; }
  const next = posToState(nr, nc);
  if (next === GOAL) return { next, reward: 10, done: true };
  if (WALLS.has(next)) return { next: state, reward: -1, done: false };
  return { next, reward: -0.05, done: false };
}
```

**What to notice:**
- If the agent tries to move into a wall, it bounces back to its original position. This is a *soft* wall penalty — the agent learns that walls are bad, but isn't destroyed.
- The grid boundary is enforced via `Math.max/min` clamping. Trying to move off the edge is a no-op.
- `done: true` only triggers on the goal — episodes also end on `stepCount >= 200` (enforced in `trainStep`).

**Why the step penalty matters:**  
Without `−0.05` per step, the agent might learn to reach the goal eventually but take a wildly inefficient path. The step penalty incentivizes *short* paths.

---

## Epsilon-Greedy Exploration

```javascript
if (Math.random() < epsilon) {
  action = Math.floor(Math.random() * N_ACTIONS);  // explore
} else {
  const q = dqn.predict(agentState);
  action = q.indexOf(Math.max(...q));               // exploit
}
```

**The explore/exploit tradeoff** is one of the central problems in RL.

- `ε = 1.0` → pure random exploration. The agent wanders aimlessly but gathers diverse experience.
- `ε = 0.05` → mostly exploitation, with 5% random actions to avoid getting stuck.

**Why not just ε = 0 eventually?**  
Even a trained agent benefits from occasional random actions. They can discover shortcuts or adapt to environment changes. `ε_min = 0.05` is hardcoded here.

**Epsilon decay:**
```javascript
epsilon = Math.max(0.05, epsilon * decay);
```
Multiplicative decay: `ε_t = ε_0 · decay^t`. With `decay = 0.995` and ~300 episodes, epsilon falls from 1.0 to ~0.22. Tune this based on how long you want exploration to last.

---

## The Replay Buffer

```javascript
class ReplayBuffer {
  constructor(cap = 2000) { this.buf = []; this.cap = cap; }

  push(t) {
    if (this.buf.length >= this.cap) this.buf.shift();  // drop oldest
    this.buf.push(t);
  }

  sample(n) {
    const b = [];
    for (let i = 0; i < n; i++)
      b.push(this.buf[Math.floor(Math.random() * this.buf.length)]);
    return b;
  }
}
```

**Why experience replay?**

Without it, you'd train on each transition immediately as it happens. But consecutive transitions are highly correlated — the agent is in nearly the same state each step. Training on correlated data destabilizes gradient descent.

Replay breaks this correlation by:
1. Storing all transitions
2. Sampling *randomly* — so each batch mixes transitions from different times and places in the grid

**Why wait for 64 samples?**
```javascript
if (buffer.size >= 64) {
  const batch = buffer.sample(32);
  ...
}
```
The buffer needs a minimum number of *diverse* transitions before training is useful. 64 is a conservative warm-up. Batches of 32 are standard in DQN.

**Note:** This buffer uses uniform random sampling. Prioritized Experience Replay (PER) — a major improvement — samples high-error transitions more often.

---

## The Neural Network Forward Pass

```javascript
forward(x) {
  const z1 = this.layer(this.W1, this.b1, x).map(relu);
  const z2 = this.layer(this.W2, this.b2, z1).map(relu);
  const z3 = this.layer(this.W3, this.b3, z2);
  return { q: z3, z1, z2 };
}

layer(W, b, x) {
  return W.map((row, i) => row.reduce((s, w, j) => s + w * x[j], 0) + b[i]);
}
```

`layer(W, b, x)` computes `Wx + b`. For each output neuron `i`:
```
output[i] = Σⱼ W[i][j] * x[j] + b[i]
```

This is a dot product between row `i` of `W` and `x`, plus bias. The `.reduce` accumulates the sum.

**Why ReLU?**  
ReLU (`max(0, x)`) is the default activation for hidden layers. It's:
- Computationally cheap
- Non-saturating for positive values (unlike sigmoid/tanh)
- Easy to differentiate: `ReLU'(x) = 1 if x > 0 else 0`

**Why no activation on the output?**  
Q-values can be any real number (positive or negative). Sigmoid would squash to [0,1], tanh to [−1,1]. We need unbounded output.

---

## Backpropagation

The `train` method implements full backprop by hand.

### Step 1: Output gradient

```javascript
const dq = new Array(4).fill(0);
dq[a] = 2 * (q[a] - target);
```

The loss is `(q[a] - target)²`. Its derivative with respect to `q[a]` is `2 * (q[a] - target)`.

Only action `a` contributes to the loss — all other output neurons get zero gradient. This is key: we only update the Q-value prediction for the action that was *actually taken*.

### Step 2: W3 and b3

```javascript
this.W3.forEach((row, i) => {
  this.b3[i] -= this.lr * dq[i];
  row.forEach((w, j) => {
    dz2[j] += dq[i] * w;           // accumulate gradient for z2
    this.W3[i][j] -= this.lr * dq[i] * z2[j];  // update weight
  });
});
```

Weight update: `W3[i][j] -= α · dq[i] · z2[j]`

This is the chain rule: `∂L/∂W3[i][j] = ∂L/∂q[i] · ∂q[i]/∂W3[i][j] = dq[i] · z2[j]`

Also, gradient flows back to `z2`: `dz2[j] = Σᵢ dq[i] · W3[i][j]`

### Step 3: Through ReLU

```javascript
const dz2r = dz2.map((d, i) => d * drelu(z2[i]));
```

ReLU's derivative is 0 where the input was ≤ 0, and 1 where it was > 0. This is the **dying ReLU** problem — neurons with consistently negative pre-activations stop learning entirely.

### Why only one sample at a time?

The `train` method is called once per sample in the batch:
```javascript
batch.forEach(({ s, a, r, ns, done }) => {
  const futureQ = done ? 0 : Math.max(...dqn.predict(ns));
  const target = r + gamma * futureQ;
  dqn.train(s, a, target);
});
```

This is **online SGD** on the batch — one update per sample. True mini-batch SGD would accumulate gradients across the batch before updating. Both approaches work; this is simpler to implement.

---

## The Bellman Target

```javascript
const futureQ = done ? 0 : Math.max(...dqn.predict(ns));
const target = r + gamma * futureQ;
```

This is the Bellman equation:
```
target = r + γ · max_a' Q(s', a')
```

If the episode is done (`done = true`), there's no future — target is just `r`.

**The bootstrap problem:**  
Notice we're using `dqn.predict(ns)` — the *same* network we're training — to compute the target. This creates a moving target: as the network improves, the target it's training toward also shifts. This is a source of instability in DQN.

The fix (not implemented here) is a **target network**: a separate copy of the network whose weights are updated slowly (e.g., every 100 episodes). The target network provides stable targets while the main network trains.

---

## Q-Value Heatmap

```javascript
const t = (maxQs[s] - minQ) / rangeQ;
const r = Math.round(t * 80);
const g = Math.round(t * 200 + 50);
const b = Math.round((1 - t) * 120 + 80);
```

Each cell is colored by the **maximum Q-value** the network assigns to that state (across all 4 actions). Higher Q = greener = the network thinks this state is valuable (i.e., close to the goal, or on a good path).

Watch the heatmap during training:
- Early: random noise, uniform colors
- Mid-training: green gradually expands from the goal outward
- Late: a clear "gradient" pointing toward the goal

This gradient is the value function being learned — it tells the agent "you're getting warmer."

---

## What's Missing (vs. Full DQN)

This demo intentionally omits a few things from the original DQN paper for clarity:

| Feature | This Demo | Full DQN |
|---------|-----------|----------|
| Target network | ❌ (same network used) | ✅ (frozen copy, periodic sync) |
| Gradient clipping | ❌ | ✅ (clips gradients to prevent explosion) |
| Huber loss | ❌ (MSE) | ✅ (more robust to outliers) |
| Optimizer | SGD | Adam (adaptive learning rates) |
| Input encoding | One-hot | Raw pixels (CNN) |
| Replay buffer sampling | Uniform | Often Prioritized (PER) |

Each of these is a potential extension to implement.
