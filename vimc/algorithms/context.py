from copy import deepcopy
import time
import numpy as np
from .base import Agent, returns_to_go, q_features, q_queries
from .predictors import Predictor
from .group_per import PREDICTION_SOURCE, ReplayGroups, STRATEGY


def nd_keep_indices(x, remove):
    """Historical nearest-older-pair removal, with bounded distance workspace."""
    from scipy.spatial.distance import cdist

    n = len(x)
    if remove <= 0:
        return np.arange(n)
    if remove >= n:
        return np.empty(0, np.int64)
    older = np.zeros(n, np.int64)
    distances = np.full(n, np.inf)
    for start in range(0, n, 128):
        stop = min(n, start + 128)
        d = cdist(x[start:stop], x, metric="sqeuclidean")
        d[np.arange(n)[None, :] >= np.arange(start, stop)[:, None]] = np.inf
        older[start:stop] = d.argmin(1)
        distances[start:stop] = d.min(1)
    removed = set()
    for i in np.argsort(distances, kind="stable"):
        if np.isfinite(distances[i]):
            removed.add(int(older[i]))
        if len(removed) == remove:
            break
    while len(removed) < remove:
        alive = np.array([i for i in range(n) if i not in removed])
        best = (float("inf"), None)
        for start in range(0, len(alive), 128):
            rows = alive[start : start + 128]
            d = cdist(x[rows], x[alive], metric="sqeuclidean")
            d[alive[None, :] >= rows[:, None]] = np.inf
            i, j = np.unravel_index(d.argmin(), d.shape)
            if d[i, j] < best[0]:
                best = (d[i, j], int(alive[j]))
        if best[1] is None:
            raise ValueError("ND could not find a removable pair")
        removed.add(best[1])
    return np.array([i for i in range(n) if i not in removed])


class ContextAgent(Agent):
    """Fit action values after complete episodes and retain their prediction provenance."""

    def __init__(self, cfg, predictor_factory=Predictor):
        self.cfg = cfg
        self.name = cfg["algorithm"]
        kind = "extratrees" if self.name == "extratrees_mc" else "tabpfn"
        self.predictor = predictor_factory(kind, cfg)
        self.rng = np.random.default_rng(cfg["seed"])
        self.context = None
        self.episode_returns = {}
        self.x = self.y = None
        self.episodes = self.rows_seen = self.evictions = self.updates = 0
        self.last_audit = {}
        self.groups = (
            ReplayGroups(cfg) if cfg.get("context_strategy") == STRATEGY else None
        )
        self._raw_buffer = None
        self._raw_end = 0

    def act(self, state, evaluation=False):
        if self.groups is not None and not evaluation:
            if self.x is None:
                action = int(self.rng.integers(self.cfg["actions"]))
                prediction = np.nan
            elif self.rng.random() < self._epsilon():
                action = int(self.rng.integers(self.cfg["actions"]))
                query = q_features(state[None], [action], self.cfg["actions"])
                prediction = float(self.predictor.predict(query)[0])
            else:
                values = self.predictor.predict(
                    q_queries(state[None], self.cfg["actions"])
                ).reshape(-1)
                action = int(values.argmax())
                prediction = float(values[action])
            return action, {
                "predicted_mc": prediction,
                "prediction_version": self.updates,
            }
        values = None
        if self.x is None:
            action = 0 if evaluation else int(self.rng.integers(self.cfg["actions"]))
        elif (
            self.name == "extratrees_mc"
            and self.cfg.get("fast_tree_exploration", False)
            and not evaluation
        ):
            # The forest does not consume this Generator. Preserve the original draw order
            # while avoiding an unused prediction on an epsilon-random action.
            if self.rng.random() < self._epsilon():
                action = int(self.rng.integers(self.cfg["actions"]))
            else:
                action = int(
                    self.predictor.predict(
                        q_queries(state[None], self.cfg["actions"])
                    ).argmax()
                )
        else:
            query = q_queries(state[None], self.cfg["actions"])
            values = self.predictor.predict(query).reshape(-1)
            action = int(values.argmax())
            if not evaluation and self.rng.random() < self._epsilon():
                action = int(self.rng.integers(self.cfg["actions"]))
        return action, {}

    def initialize_experts(self, trajectories):
        if self.context is not None or self.rows_seen:
            raise ValueError("Expert initialization requires an empty context")
        rows = []
        for i, t in enumerate(trajectories):
            n = len(t["a"])
            d = {
                k: np.array(t[k], copy=True)
                for k in ("s", "a", "r", "next_s", "terminated", "truncated")
            }
            if self.name != "icr_nd":
                del d["next_s"]
            d["return_to_go"] = returns_to_go(d["r"], self.cfg["gamma"])
            d["episode"] = np.full(n, i - len(trajectories), np.int64)
            d["row_id"] = np.arange(self.rows_seen, self.rows_seen + n)
            self.rows_seen += n
            self.episode_returns[i - len(trajectories)] = float(d["r"].sum())
            rows.append(d)
        if self.rows_seen > self.cfg["budget"]:
            raise ValueError("Context cannot hold all expert transitions")
        self.context = {k: np.concatenate([d[k] for d in rows]) for k in rows[0]}
        return self._update_context(None, time.monotonic())

    def _epsilon(self):
        if self.cfg.get("epsilon_schedule") == "donkey_600":
            return max(0.01, 0.7 * (0.01 / 0.7) ** (self.episodes / 600))
        return max(
            self.cfg["epsilon_min"],
            self.cfg["epsilon0"]
            * self.cfg["epsilon_decay"] ** max(0, self.episodes - 1),
        )

    def _fit(self, x, y, *, owned=False):
        self.predictor.fit(x, y)
        self.x, self.y = (x, y) if owned else (x.copy(), y.copy())

    def _append_group_rows(self, data, old_size):
        # The model and checkpoint see a contiguous FIFO slice. Append into spare
        # space; copy survivors only on growth/compaction, preserving older views.
        capacity = self.cfg["budget"]
        added = len(data["a"])
        size = len(self.groups.fifo)
        new_rows = min(size, added)
        old_rows = size - new_rows
        buffer = self._raw_buffer
        if (
            buffer is None
            or self._raw_end + new_rows > len(buffer["a"])
            or any(
                not np.can_cast(v.dtype, buffer[k].dtype, casting="safe")
                for k, v in data.items()
            )
        ):
            allocated = len(buffer["a"]) if buffer is not None else 0
            slots = max(size, min(64, capacity), 2 * allocated)
            if slots >= capacity:
                slots = capacity + max(1, min(4096, capacity // 8))
            buffer = {}
            for k, v in data.items():
                dtype = (
                    np.result_type(v.dtype, self.context[k].dtype)
                    if self.context is not None
                    else v.dtype
                )
                buffer[k] = np.empty((slots, *v.shape[1:]), dtype)
                if old_rows:
                    buffer[k][:old_rows] = self.context[k][-old_rows:]
            self._raw_buffer, self._raw_end = buffer, old_rows
        end = self._raw_end + new_rows
        for k, v in data.items():
            buffer[k][self._raw_end : end] = v[-new_rows:]
        self.context = {k: v[end - size : end] for k, v in buffer.items()}
        self._raw_end = end
        self.evictions += old_size + added - size

    def end_episode(self, trajectory, episode, flush=False):
        import os

        lock_path = os.environ.get("ICR_FQI_LOCK")
        if lock_path and self.name == "icr_nd":
            import fcntl

            with open(lock_path, "a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                return self._end_episode(trajectory, episode, flush)
        return self._end_episode(trajectory, episode, flush)

    def _end_episode(self, trajectory, episode, flush=False):
        started = time.monotonic()
        n = len(trajectory["r"])
        if not n or not (trajectory["terminated"][-1] or trajectory["truncated"][-1]):
            raise ValueError("Only completed, nonempty trajectories may enter context")
        data = {
            k: (
                np.asarray(trajectory[k])
                if self.groups is not None
                else np.array(trajectory[k], copy=True)
            )
            for k in ("s", "a", "r", "next_s", "terminated", "truncated")
        }
        if not all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("Nonfinite trajectory")
        data["return_to_go"] = returns_to_go(data["r"], self.cfg["gamma"])
        data["episode"] = np.full(n, episode, np.int64)
        data["row_id"] = np.arange(self.rows_seen, self.rows_seen + n)
        group_seconds = extra_evictions = 0
        if self.groups is not None:
            group_seconds, extra_evictions = self._append_groups(
                trajectory, data, episode, n
            )
        if self.name != "icr_nd":
            del data["next_s"]
        self.rows_seen += n
        self.episodes = episode + 1
        total = float(np.sum(data["r"]))
        icr = self.name == "icr_nd"
        threshold = (
            float(np.quantile(list(self.episode_returns.values()), 0.95))
            if icr and self.episode_returns
            else None
        )
        if threshold is not None and total <= threshold:
            self.last_audit = {
                "accepted": False,
                "threshold": threshold,
                "context_rows": len(self.context["a"]),
                "model_fits": 0,
                "update_seconds": time.monotonic() - started,
            }
            return self.last_audit
        budget = self.cfg["budget"]
        old_size = len(self.context["a"]) if self.context is not None else 0
        if self.groups is not None:
            self._append_group_rows(data, old_size)
        elif self.context is None:
            self.context = data
        else:
            if self.name == "icr_nd":
                excess = max(0, old_size + n - budget)
                keep = nd_keep_indices(
                    q_features(
                        self.context["s"], self.context["a"], self.cfg["actions"]
                    ),
                    excess,
                )
                self.context = {k: v[keep] for k, v in self.context.items()}
                self.evictions += old_size - len(keep)
            self.context = {k: np.concatenate((self.context[k], data[k])) for k in data}
        size = len(self.context["a"])
        if size > budget:
            keep = slice(0, budget) if icr else slice(size - budget, size)
            self.context = {k: v[keep] for k, v in self.context.items()}
            self.evictions += size - budget
        self.episode_returns[episode] = total
        if self.groups is not None:
            first = int(self.context["episode"][0])
            self.episode_returns = {
                e: r for e, r in self.episode_returns.items() if e >= first
            }
        else:
            alive = set(self.context["episode"].tolist())
            self.episode_returns = {
                e: r for e, r in self.episode_returns.items() if e in alive
            }
        return self._update_context(
            threshold, started, episode, old_size, n, group_seconds, extra_evictions
        )

    def _update_context(
        self,
        threshold,
        started,
        episode=0,
        old_size=0,
        n=0,
        group_seconds=0,
        extra_evictions=0,
    ):
        d = self.context
        if self.groups is None:
            x = q_features(d["s"], d["a"], self.cfg["actions"])
        before = self.predictor.fits
        audit = {}
        if self.name == "icr_nd":
            reward = d["r"].astype(np.float64) + self.rng.uniform(
                0, self.cfg["target_jitter"], len(x)
            )
            y = reward.copy()
            queries = q_queries(d["next_s"], self.cfg["actions"])
            done = d["terminated"] | d["truncated"]
            from .query_plan import FixedBatchQueries

            query_plan = FixedBatchQueries(
                queries,
                self.cfg.get("fqi_query_batch", 128),
                self.cfg.get("deduplicate_fqi_queries", False),
            )
            audit.update(query_plan.metrics())
            for iteration in range(self.cfg["fqi_iterations"]):
                self._fit(x, y)
                if iteration + 1 < self.cfg["fqi_iterations"]:
                    q = query_plan.predict(self.predictor)
                    y = reward + self.cfg["gamma"] * (~done) * q.reshape(
                        -1, self.cfg["actions"]
                    ).max(1)
        elif self.groups is not None:
            start = time.monotonic()
            selected, labels, audit = self.groups.select(
                d["row_id"], d["return_to_go"], episode
            )
            selection_seconds = time.monotonic() - start
            start = time.monotonic()
            self._fit(
                q_features(d["s"][selected], d["a"][selected], self.cfg["actions"]),
                labels,
                owned=True,
            )
            for stats in audit["groups"]:
                if stats["m"]:
                    self.groups.groups[stats["gid"]].last_selected_episode = episode
            audit.update(
                group_seconds=group_seconds,
                selection_seconds=selection_seconds,
                fit_seconds=time.monotonic() - start,
                coverage_fifo_deleted=extra_evictions,
                fifo_deleted=old_size + n - len(d["a"]),
                model_version=self.updates + 1,
            )
        else:
            self._fit(x, d["return_to_go"])
        self.updates += 1
        self.last_audit = dict(
            accepted=True,
            threshold=threshold,
            context_rows=len(d["a"]),
            evictions=self.evictions,
            model_fits=self.predictor.fits - before,
            update_seconds=time.monotonic() - started,
            **audit,
        )
        return self.last_audit

    def _state_fields(self):
        state = dict(
            context=self.context,
            episode_returns=self.episode_returns,
            x=self.x,
            y=self.y,
            episodes=self.episodes,
            rows_seen=self.rows_seen,
            evictions=self.evictions,
            updates=self.updates,
            rng=self.rng.bit_generator.state,
            last_audit=self.last_audit,
            predictor_fits=self.predictor.fits,
        )
        if self.groups is not None:
            state.update(replay_groups=self.groups, prediction_source=PREDICTION_SOURCE)
        return state

    def state_dict(self):
        return deepcopy(self._state_fields())

    def checkpoint_state(self):
        """Live references for synchronous writes. Honor subclasses with additional state."""
        if type(self).state_dict is not ContextAgent.state_dict:
            return self.state_dict()
        return self._state_fields()

    def load_state_dict(self, state):
        if self.groups is not None:
            if "replay_groups" not in state:
                raise ValueError(
                    "Checkpoint lacks action-time VIMC-Pro replay metadata"
                )
            groups = deepcopy(state["replay_groups"])
            groups.validate_predictions(
                state["context"], state["prediction_source"], state["updates"]
            )
            self.groups = groups
        for key in (
            "context",
            "episode_returns",
            "x",
            "y",
            "episodes",
            "rows_seen",
            "evictions",
            "updates",
            "last_audit",
        ):
            setattr(self, key, deepcopy(state[key]))
        self._raw_buffer, self._raw_end = None, 0
        self.rng.bit_generator.state = deepcopy(state["rng"])
        if self.x is not None:
            self.predictor.fit(self.x, self.y)
        self.predictor.fits = state["predictor_fits"]

    def _append_groups(self, trajectory, data, episode, n):
        if episode != self.episodes or np.any(
            data["terminated"][:-1] | data["truncated"][:-1]
        ):
            raise ValueError("Expected next complete training episode")
        if data["next_s"].shape != (n, self.cfg["features"]) or any(
            data[key].shape != (n,) for key in ("r", "terminated", "truncated")
        ):
            raise ValueError("Misaligned VIMC-Pro transition fields")
        data["decision_clock"] = np.asarray(trajectory["decision_clock"])
        if self.groups.clock == "remaining":
            data["decision_total"] = np.asarray(trajectory["decision_total"])
        predictions = np.asarray(trajectory["predicted_mc"], dtype=np.float64)
        versions = np.asarray(trajectory["prediction_version"])
        if (
            versions.shape != (n,)
            or versions.dtype.kind not in "iu"
            or np.any(versions != self.updates)
            or predictions.shape != (n,)
            or not (
                np.isnan(predictions).all()
                if self.x is None
                else np.isfinite(predictions).all()
            )
        ):
            raise ValueError(
                "Invalid action-time MC prediction or collecting model version"
            )
        data.update(predicted_mc=predictions, prediction_version=versions)
        group_start = time.monotonic()
        extra_evictions = self.groups.append_episode(
            data["s"],
            data["a"],
            data["decision_clock"],
            data.get("decision_total"),
            data["return_to_go"],
            episode,
            predicted_mc=predictions,
            require_coverage=True,
        )
        group_seconds = time.monotonic() - group_start
        return group_seconds, extra_evictions
