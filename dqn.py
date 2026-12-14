"""Small numpy DQN matching the submitted configuration:
6 -> 8 (ReLU) -> 8 (ReLU) -> 18, Adam lr 1e-3, gamma 0.98, batch 16, replay 500,
epsilon 1.0 decaying x0.99 per episode to 0.05, target update every 10 episodes,
120 episodes x 40 steps."""
import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(x) for x in self.W + self.b]
        self.v = [np.zeros_like(x) for x in self.W + self.b]
        self.t = 0

    def forward(self, x, keep=False):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W + b
            if i < len(self.W) - 1:
                x = np.maximum(x, 0)
            acts.append(x)
        return (x, acts) if keep else x

    def train_step(self, x, target, lr):
        y, acts = self.forward(x, keep=True)
        g = 2 * (y - target) / y.size  # MSE gradient (Keras mean over all outputs)
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ g
            gb[i] = g.sum(0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        self.t += 1
        params, grads = self.W + self.b, gW + gb
        for j, (p, gr) in enumerate(zip(params, grads)):
            self.m[j] = 0.9 * self.m[j] + 0.1 * gr
            self.v[j] = 0.999 * self.v[j] + 0.001 * gr ** 2
            mh = self.m[j] / (1 - 0.9 ** self.t)
            vh = self.v[j] / (1 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-7)

    def copy_from(self, other):
        self.W = [w.copy() for w in other.W]
        self.b = [b.copy() for b in other.b]


def train_dqn(env, seed, episodes=120, steps=40, hidden=(8, 8), lr=1e-3, gamma=0.98,
              eps_decay=0.99, eps_min=0.05, batch=16, mem=500, target_every=10):
    rng = np.random.default_rng(seed)
    env.rng = rng
    sizes = [len(env.reset()), *hidden, env.n_actions]
    q, qt = MLP(sizes, rng), MLP(sizes, rng)
    qt.copy_from(q)
    memory, eps = [], 1.0
    finals, best, best_p, n_evals, infeasible = [], np.inf, None, 0, 0
    for ep in range(episodes):
        s = env.reset()
        for _ in range(steps):
            a = rng.integers(env.n_actions) if rng.random() < eps else int(np.argmax(q.forward(s[None])[0]))
            s2, r = env.step(a)
            n_evals += 1
            infeasible += env.quality() < 0.95
            memory.append((s, a, r, s2))
            if len(memory) > mem: memory.pop(0)
            if len(memory) >= batch:
                idx = rng.choice(len(memory), batch, replace=False)
                S = np.array([memory[i][0] for i in idx]); A = np.array([memory[i][1] for i in idx])
                Rw = np.array([memory[i][2] for i in idx]); S2 = np.array([memory[i][3] for i in idx])
                tgt = q.forward(S)
                tgt[np.arange(batch), A] = Rw + gamma * qt.forward(S2).max(1)
                q.train_step(S, tgt, lr)
            s = s2
        if ep % target_every == 0: qt.copy_from(q)
        if eps > eps_min: eps *= eps_decay
        ct = env.cycle_time(); finals.append(ct)
        if ct < best: best, best_p = ct, dict(env.p)
    # greedy roll-out of the learned policy (epsilon = 0)
    s = env.reset()
    for _ in range(steps):
        s, _ = env.step(int(np.argmax(q.forward(s[None])[0])))
    return {
        'finals': finals, 'sustained_ct': float(np.mean(finals[-20:])), 'peak_ct': float(best),
        'peak_params': best_p, 'greedy_ct': float(env.cycle_time()), 'greedy_params': dict(env.p),
        'greedy_quality': float(env.quality()), 'evals': n_evals, 'infeasible_frac': infeasible / n_evals,
        'eps_final': eps,
    }
