import math
from collections import deque
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class NoisyLinear(nn.Module):
    def __init__(self, inputs, outputs, sigma=0.5):
        super().__init__()
        self.mu_w = nn.Parameter(torch.empty(outputs, inputs))
        self.sd_w = nn.Parameter(
            torch.full((outputs, inputs), sigma / math.sqrt(inputs))
        )
        self.mu_b = nn.Parameter(torch.empty(outputs))
        self.sd_b = nn.Parameter(torch.full((outputs,), sigma / math.sqrt(outputs)))
        self.register_buffer("noise_w", torch.empty(outputs, inputs))
        self.register_buffer("noise_b", torch.empty(outputs))
        nn.init.uniform_(self.mu_w, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))
        nn.init.uniform_(self.mu_b, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))
        self.reset_noise()

    def reset_noise(self):
        def draw(n):
            x = torch.randn(n, device=self.mu_w.device)
            return x.sign() * x.abs().sqrt()

        x, y = draw(self.mu_w.shape[1]), draw(self.mu_w.shape[0])
        self.noise_w.copy_(y[:, None] * x[None, :])
        self.noise_b.copy_(y)

    def forward(self, x):
        if self.training:
            return F.linear(
                x,
                self.mu_w + self.sd_w * self.noise_w,
                self.mu_b + self.sd_b * self.noise_b,
            )
        return F.linear(x, self.mu_w, self.mu_b)


class RainbowNet(nn.Module):
    def __init__(
        self,
        features=768,
        actions=5,
        hidden=512,
        atoms=51,
        vmin=-150.0,
        vmax=1000.0,
        sigma=0.5,
    ):
        super().__init__()
        self.actions = actions
        self.atoms = atoms
        self.register_buffer("support", torch.linspace(vmin, vmax, atoms))
        self.normalizer = nn.LayerNorm(features)
        self.value = nn.Sequential(
            NoisyLinear(features, hidden, sigma),
            nn.ReLU(),
            NoisyLinear(hidden, atoms, sigma),
        )
        self.advantage = nn.Sequential(
            NoisyLinear(features, hidden, sigma),
            nn.ReLU(),
            NoisyLinear(hidden, actions * atoms, sigma),
        )

    def forward(self, x, log=False):
        x = self.normalizer(x)
        value = self.value(x).view(-1, 1, self.atoms)
        advantage = self.advantage(x).view(-1, self.actions, self.atoms)
        logits = value + advantage - advantage.mean(dim=1, keepdim=True)
        return F.log_softmax(logits, -1) if log else F.softmax(logits, -1)

    def reset_noise(self):
        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()

    def q(self, x):
        return (self(x) * self.support).sum(-1)


def categorical_projection(probabilities, rewards, discounts, support):
    batch, atoms = probabilities.shape
    tz = rewards[:, None] + discounts[:, None] * support[None, :]
    clipped = ((tz < support[0]) | (tz > support[-1])).float().mul(probabilities).sum(1)
    pos = (tz.clamp(support[0], support[-1]) - support[0]) / (support[1] - support[0])
    low = pos.floor().long().clamp(0, atoms - 1)
    high = pos.ceil().long().clamp(0, atoms - 1)
    result = torch.zeros_like(probabilities)
    result.scatter_add_(
        1, low, probabilities * (high.to(pos.dtype) - pos + (low == high).to(pos.dtype))
    )
    result.scatter_add_(1, high, probabilities * (pos - low.to(pos.dtype)))
    return result, clipped


def double_distribution(online, target, next_states):
    actions = online.q(next_states).argmax(1)
    return target(next_states)[
        torch.arange(len(actions), device=actions.device), actions
    ]


class NStep:
    def __init__(self, n=3, gamma=0.99):
        self.n = n
        self.gamma = gamma
        self.pending = deque()

    def append(self, s, a, r, ns, terminal):
        self.pending.append(
            (
                np.array(s, copy=True),
                int(a),
                float(r),
                np.array(ns, copy=True),
                bool(terminal),
            )
        )
        output = []
        while len(self.pending) >= self.n or (terminal and self.pending):
            reward = 0.0
            discount = 1.0
            last = None
            for item in list(self.pending)[: self.n]:
                reward += discount * item[2]
                discount *= self.gamma
                last = item
                if item[4]:
                    discount = 0.0
                    break
            first = self.pending.popleft()
            output.append((first[0], first[1], reward, last[3], discount))
        return output


class Replay:
    def __init__(self, capacity, features, alpha=0.5):
        self.capacity = capacity
        self.alpha = alpha
        self.size = 0
        self.position = 0
        self.seen = 0
        self.maximum = 1.0
        self.s = np.empty((capacity, features), np.float32)
        self.ns = np.empty_like(self.s)
        self.a = np.empty(capacity, np.int64)
        self.r = np.empty(capacity, np.float32)
        self.discount = np.empty(capacity, np.float32)
        self.priorities = np.zeros(capacity, np.float64)
        self.leaves = 1 << (capacity - 1).bit_length()
        self.sums = np.zeros(2 * self.leaves, np.float64)
        self.mins = np.full(2 * self.leaves, np.inf, np.float64)

    def priorities_update(self, indices, values):
        indices = np.asarray(indices, dtype=np.int64)
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Priorities must be positive and finite")
        for i, value in zip(indices, values):
            self.priorities[i] = value
            self.maximum = max(self.maximum, float(value))
            node = self.leaves + int(i)
            self.sums[node] = self.mins[node] = value**self.alpha
            node //= 2
            while node:
                self.sums[node] = self.sums[2 * node] + self.sums[2 * node + 1]
                self.mins[node] = min(self.mins[2 * node], self.mins[2 * node + 1])
                node //= 2

    def add(self, transition):
        s, a, r, ns, d = transition
        i = self.position
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.ns[i] = ns
        self.discount[i] = d
        self.priorities_update([i], [self.maximum])
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        self.seen += 1

    def sample(self, batch, beta, rng):
        if not self.size:
            raise ValueError("Empty replay")
        total = self.sums[1]
        values = (np.arange(batch) + rng.random(batch)) * total / batch
        nodes = np.ones(batch, dtype=np.int64)
        while nodes[0] < self.leaves:
            left = nodes * 2
            go_right = values >= self.sums[left]
            values -= np.where(go_right, self.sums[left], 0)
            nodes = left + go_right
        indices = nodes - self.leaves
        probabilities = self.sums[nodes] / total
        minimum = self.mins[1] / total
        weights = (probabilities / minimum) ** (-beta)
        return indices, (
            self.s[indices],
            self.a[indices],
            self.r[indices],
            self.ns[indices],
            self.discount[indices],
            weights.astype(np.float32),
        )

    def metadata(self):
        return dict(
            size=self.size,
            position=self.position,
            seen=self.seen,
            maximum=self.maximum,
            priorities=self.priorities[: self.size].copy(),
        )

    def restore_metadata(self, state):
        assert (self.size, self.position, self.seen) == (
            state["size"],
            state["position"],
            state["seen"],
        )
        self.priorities_update(np.arange(self.size), state["priorities"])
        self.maximum = state["maximum"]


class RainbowAgent:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = torch.device(device)
        args = dict(
            features=cfg["features"],
            actions=cfg["actions"],
            hidden=cfg["hidden"],
            atoms=cfg["atoms"],
            vmin=cfg["vmin"],
            vmax=cfg["vmax"],
            sigma=cfg["noisy_std"],
        )
        self.online = RainbowNet(**args).to(device)
        self.target = RainbowNet(**args).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online.parameters(), lr=cfg["learning_rate"], eps=cfg["adam_eps"]
        )
        self.updates = 0
        self.target_updates = 0

    @torch.no_grad()
    def act(self, state, evaluation=False, resample=True):
        self.online.train(not evaluation)
        if not evaluation and resample:
            self.online.reset_noise()
        action = (
            self.online.q(
                torch.as_tensor(state, dtype=torch.float32, device=self.device)[None]
            )
            .argmax(1)
            .item()
        )
        return int(action)

    def learn(self, replay, rng, step):
        cfg = self.cfg
        beta = cfg["beta_start"] + (1 - cfg["beta_start"]) * min(
            1.0,
            max(0.0, step - cfg["learning_starts"])
            / (cfg["max_decisions"] - cfg["learning_starts"]),
        )
        indices, data = replay.sample(cfg["batch_size"], beta, rng)
        s, a, r, ns, d, w = [torch.as_tensor(v, device=self.device) for v in data]
        self.online.train()
        self.target.train()
        self.online.reset_noise()
        self.target.reset_noise()
        predicted = self.online(s, log=True)[
            torch.arange(len(a), device=self.device), a
        ]
        with torch.no_grad():
            next_probs = double_distribution(self.online, self.target, ns)
            target, clipped = categorical_projection(
                next_probs, r, d, self.online.support
            )
        loss = -(target * predicted).sum(1)
        self.optimizer.zero_grad(set_to_none=True)
        objective = (w * loss).mean()
        if not torch.isfinite(objective):
            raise FloatingPointError("Non-finite Rainbow loss")
        objective.backward()
        norm = nn.utils.clip_grad_norm_(
            self.online.parameters(), cfg["gradient_clip"], error_if_nonfinite=True
        )
        self.optimizer.step()
        self.updates += 1
        with torch.no_grad():
            priority = (target * (target.clamp_min(1e-12).log() - predicted)).sum(
                1
            ).clamp_min(0) + cfg["priority_eps"]
        replay.priorities_update(indices, priority.cpu().numpy())
        return dict(
            loss=float(objective.detach()),
            gradient_norm=float(norm),
            priority_mean=float(priority.mean()),
            projection_clipped_mass=float(clipped.mean()),
            beta=beta,
        )

    def sync_target(self):
        self.target.load_state_dict(self.online.state_dict())
        self.target_updates += 1

    def state_dict(self):
        return dict(
            online=self.online.state_dict(),
            target=self.target.state_dict(),
            optimizer=self.optimizer.state_dict(),
            updates=self.updates,
            target_updates=self.target_updates,
        )

    def load_state_dict(self, state):
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        self.target_updates = state["target_updates"]
