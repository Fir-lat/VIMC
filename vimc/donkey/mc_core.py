from __future__ import annotations

import threading
from contextlib import nullcontext

import numpy as np
import torch


def features(states, actions, n_actions):
    states = np.asarray(states, dtype=np.float32)
    return np.concatenate(
        [states, np.eye(n_actions, dtype=np.float32)[np.asarray(actions, dtype=int)]],
        axis=1,
    )


def returns_to_go(rewards, gamma):
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("Discount must be finite and in [0,1]")
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 1 or not len(rewards) or not np.isfinite(rewards).all():
        raise ValueError("A finite, nonempty reward sequence is required")
    values = np.empty_like(rewards)
    carry = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        carry = float(rewards[t]) + gamma * carry
        values[t] = carry
    return values


class MCContext:
    def __init__(self, budget, n_actions, strategy="fifo", admission_rule="all"):
        if budget <= 0 or n_actions < 2:
            raise ValueError("Invalid MC context configuration")
        self.budget, self.n_actions = budget, n_actions
        if strategy != "fifo" or admission_rule != "all":
            raise ValueError("Unknown context/admission rule")
        self.strategy, self.admission_rule = strategy, admission_rule
        self.returns = {}
        self.data, self.next_id = None, 0

    def __len__(self):
        return 0 if self.data is None else len(self.data["r"])

    def add(self, episode_id, trajectory, gamma):
        n = len(trajectory["r"])
        if not 0 < n <= self.budget:
            raise ValueError("Incoming episode must fit the context capacity")
        required = [
            "s",
            "a",
            "r",
            "raw_r",
            "shaped_r",
            "terminated",
            "truncated",
            "step",
        ]
        new = {k: np.asarray(trajectory[k]).copy() for k in required}
        if any(len(v) != n for v in new.values()):
            raise ValueError("Trajectory arrays differ in length")
        ends = np.logical_or(new["terminated"], new["truncated"])
        if not ends[-1] or ends[:-1].any():
            raise ValueError("Only complete, single-episode trajectories are eligible")
        if np.any(new["a"] < 0) or np.any(new["a"] >= self.n_actions):
            raise ValueError("Invalid action")
        new["return_to_go"] = returns_to_go(new["r"], gamma)
        total_return = float(new["r"].sum())
        before = len(self)
        result = dict(
            accepted=True,
            admission_rule=self.admission_rule,
            context_strategy=self.strategy,
            threshold=None,
            total_return=total_return,
            threshold_episodes=len(self.returns),
            before=before,
            after=before,
            added=0,
            removed=0,
            removed_row_ids=[],
            incoming_row_ids=[],
            clipped=0,
            reason=None,
        )
        new["episode"] = np.full(n, episode_id, dtype=np.int64)
        new["row_id"] = np.arange(self.next_id, self.next_id + n, dtype=np.int64)
        before, removed = len(self), np.empty(0, np.int64)
        if self.data is not None and len(self) + n > self.budget:
            excess = len(self) + n - self.budget
            keep = np.arange(excess, len(self))
            removed = np.setdiff1d(self.data["row_id"], self.data["row_id"][keep])
            self.data = {k: v[keep] for k, v in self.data.items()}
        self.data = (
            new
            if self.data is None
            else {k: np.concatenate([self.data[k], v]) for k, v in new.items()}
        )
        self.returns[episode_id] = total_return
        active = set(self.data["episode"].tolist())
        self.returns = {k: v for k, v in self.returns.items() if k in active}
        self.next_id += n
        assert len(self) <= self.budget
        assert set(new["row_id"]).issubset(self.data["row_id"])
        result.update(
            after=len(self),
            added=len(new["r"]),
            clipped=n - len(new["r"]),
            removed=len(removed),
            removed_row_ids=removed.tolist(),
            incoming_row_ids=new["row_id"].tolist(),
        )
        return result


class MCRegressor:
    def __init__(self, cfg):
        from tabpfn import TabPFNRegressor

        self.cfg = cfg
        self.model = TabPFNRegressor(
            device=cfg["device"],
            model_path=cfg["model_path"],
            n_estimators=cfg["n_estimators"],
            random_state=cfg["seed"],
            fit_mode="fit_with_cache",
            keep_cache_on_device=True,
            n_preprocessing_jobs=1,
            show_progress_bar=False,
        )
        self.constant = None
        self.fit_calls = 0
        self.numeric = None
        self._predict_lock = threading.RLock()

    def fit(self, x, y):
        y = np.asarray(y, dtype=np.float64)
        if not len(y) or not np.isfinite(y).all() or len(y) != len(x):
            raise ValueError("Invalid MC regression labels")
        if len(np.unique(y)) == 1:
            self.constant, self.fitted = float(y[0]), True
        else:
            self.constant = None
            with torch.no_grad():
                self.model.fit(x, y)
            for model in self.model.models_:
                model.eval().requires_grad_(False)
            assert self.model.n_features_in_ == x.shape[1]
            assert self.model.n_train_samples_ == len(y)
        if self.cfg["fast_numeric_preprocessing"] and self.constant is None:
            from vimc.algorithms.numeric_preprocessing import for_estimator

            self.numeric = for_estimator(self.model)
        else:
            self.numeric = None
        self.fit_calls += 1

    def predict(self, x):
        if self.constant is not None:
            return np.full(len(x), self.constant, dtype=np.float64)
        with (
            self._predict_lock,
            torch.no_grad(),
            self.numeric.activate() if self.numeric is not None else nullcontext(),
        ):
            return self.model.predict(x)

    def fit_context(self, context):
        d = context.data
        self.fit(features(d["s"], d["a"], context.n_actions), d["return_to_go"])
