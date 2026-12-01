from copy import deepcopy
import numpy as np
from .base import Agent


class KNNTDAgent(Agent):
    """Online kNN-TD(0), with a bounded FIFO of encountered visual prototypes."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg["seed"])
        self.states = np.empty((cfg["budget"], cfg["features"]), np.float32)
        self.q = np.zeros((cfg["budget"], cfg["actions"]), np.float64)
        self.size = self.position = self.count = self.episodes = self.updates = 0
        self.expert_rows = 0
        self.mean = np.zeros(cfg["features"], np.float64)
        self.m2 = self.mean.copy()

    def initialize_experts(self, trajectories):
        from .base import returns_to_go

        if self.size or self.count or self.updates:
            raise ValueError("Expert prototype initialization requires a fresh learner")
        if sum(len(t["a"]) for t in trajectories) > self.cfg["budget"]:
            raise ValueError("Expert data exceeds prototype capacity")
        for t in trajectories:
            labels = returns_to_go(t["r"], self.cfg["gamma"])
            for state, action, target in zip(t["s"], t["a"], labels):
                initial = self.values(state)
                self.count += 1
                delta = state - self.mean
                self.mean += delta / self.count
                self.m2 += delta * (state - self.mean)
                self.states[self.position] = state
                self.q[self.position] = initial
                self.q[self.position, int(action)] = target
                self.position = (self.position + 1) % self.cfg["budget"]
                self.size = min(self.size + 1, self.cfg["budget"])
        self.expert_rows = self.size
        return dict(
            context_rows=self.size,
            expert_rows=self.expert_rows,
            online_updates=self.updates,
            initialization="expert_mc_action_values_with_neighbor_initialization_for_other_actions",
        )

    def neighbors(self, state):
        if not self.size:
            return np.empty(0, np.int64), np.empty(0)
        scale = np.sqrt(np.maximum(self.m2 / max(1, self.count - 1), 1e-6))
        distance = np.square((self.states[: self.size] - state) / scale).sum(1)
        # Stable ordering makes duplicate-state ties reproducible across resumes.
        k = min(self.cfg["knn_k"], self.size)
        cutoff = np.partition(distance, k - 1)[k - 1]
        nearer = np.flatnonzero(distance < cutoff)
        tied = np.flatnonzero(distance == cutoff)[: k - len(nearer)]
        candidates = np.concatenate((nearer, tied))
        ids = candidates[np.argsort(distance[candidates], kind="stable")]
        weights = 1.0 / (1.0 + distance[ids])
        return ids, weights / weights.sum()

    def values(self, state):
        ids, weights = self.neighbors(state)
        return weights @ self.q[ids] if len(ids) else np.zeros(self.cfg["actions"])

    def act(self, state, evaluation=False):
        if not evaluation:
            epsilon = (
                1.0
                if self.episodes == 0 and not self.expert_rows
                else max(
                    self.cfg["epsilon_min"],
                    self.cfg["epsilon0"]
                    * self.cfg["epsilon_decay"] ** max(0, self.episodes - 1),
                )
            )
            if self.rng.random() < epsilon:
                return int(self.rng.integers(self.cfg["actions"])), {}
        return int(self.values(state).argmax()), {}

    def observe(self, t):
        initial = self.values(t["s"])
        self.count += 1
        delta = t["s"] - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (t["s"] - self.mean)
        self.states[self.position] = t["s"]
        self.q[self.position] = initial
        self.position = (self.position + 1) % self.cfg["budget"]
        self.size = min(self.size + 1, self.cfg["budget"])
        ids, weights = self.neighbors(t["s"])
        prediction = float(weights @ self.q[ids, t["a"]])
        future = (
            0.0
            if t["terminated"] or t["truncated"]
            else float(self.values(t["next_s"]).max())
        )
        error = float(t["r"]) + self.cfg["gamma"] * future - prediction
        self.q[ids, t["a"]] += self.cfg["td_learning_rate"] * error * weights
        if not np.isfinite(self.q[ids]).all():
            raise FloatingPointError("Nonfinite kNN-TD values")
        self.updates += 1

    def end_episode(self, trajectory, episode, flush=False):
        self.episodes = episode + 1
        return dict(
            updates=self.updates,
            context_rows=self.size,
            rows_seen=self.count,
            evictions=max(0, self.count - self.cfg["budget"]),
        )

    def state_dict(self):
        return deepcopy(
            dict(
                states=self.states[: self.size],
                q=self.q[: self.size],
                size=self.size,
                position=self.position,
                count=self.count,
                mean=self.mean,
                m2=self.m2,
                episodes=self.episodes,
                updates=self.updates,
                expert_rows=self.expert_rows,
                rng=self.rng.bit_generator.state,
            )
        )

    def load_state_dict(self, state):
        self.states[: state["size"]] = state["states"]
        self.q[: state["size"]] = state["q"]
        for key in ("size", "position", "count", "mean", "m2", "episodes", "updates"):
            setattr(self, key, deepcopy(state[key]))
        self.expert_rows = state["expert_rows"]
        self.rng.bit_generator.state = deepcopy(state["rng"])
