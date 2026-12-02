"""Donkey round adapter. Expert transitions are an immutable prefix of every fit."""

from .policy_core import STATE_DIM, N_ACTIONS

import json
import pickle
import numpy as np
from ..algorithms.vimc_pro import ReplayGroups
from .mc_core import MCContext
from .storage import Store, atomic, digest, save_json


class PinnedContext:
    def __init__(self, cfg, expert):
        self.expert = expert
        self.pinned = len(expert)
        np.testing.assert_array_equal(expert.data["row_id"], np.arange(self.pinned))
        if self.pinned != cfg["initial_context_rows"] or self.pinned >= cfg["budget"]:
            raise ValueError("Expert rows differ from the configured context capacity")
        opts = dict(
            cfg["context_curation"],
            fit_capacity=cfg["context_curation"]["fit_capacity"] - self.pinned,
        )
        self.groups = ReplayGroups(
            dict(
                algorithm=cfg["algorithm"],
                budget=cfg["budget"] - self.pinned,
                features=STATE_DIM,
                actions=N_ACTIONS,
                context_curation=opts,
                group_adapter=cfg["group_adapter"],
            )
        )
        self.online = MCContext(self.groups.capacity, N_ACTIONS, strategy="fifo")
        self.online.next_id = expert.next_id
        self.predicted_mc = np.empty(0)
        self.prediction_version = np.empty(0, np.int64)
        self.selected = np.empty(0, np.int64)
        self.labels = np.empty(0)
        self.audit = None
        self.horizon = cfg["max_steps"]

    def __len__(self):
        return self.pinned + len(self.online)

    def add(self, episode, t, gamma, version):
        a = t["a"]
        q = t["predicted_mc"]
        np.testing.assert_array_equal(q, t["predictions"][np.arange(len(a)), a])
        if not np.isfinite(q).all() or not np.all(t["prediction_version"] == version):
            raise ValueError("Invalid action-time MC provenance")
        np.testing.assert_array_equal(t["step"], np.arange(len(a)))
        receipt = self.online.add(episode, t, gamma)
        d = self.online.data
        self.groups.append_episode(
            t["s"],
            a,
            self.horizon - t["step"],
            np.full(len(a), self.horizon),
            d["return_to_go"][-len(a) :],
            episode,
            predicted_mc=q,
        )
        self.predicted_mc = np.concatenate((self.predicted_mc, q))[
            -self.groups.capacity :
        ]
        self.prediction_version = np.concatenate(
            (self.prediction_version, t["prediction_version"])
        )[-self.groups.capacity :]
        return receipt

    def select(self, episode):
        d = self.online.data
        self.selected, self.labels, self.audit = self.groups.select(
            d["row_id"], d["return_to_go"], episode
        )
        self.audit.update(
            pinned_experts=self.pinned,
            total_fit_rows=self.pinned + len(self.labels),
            total_bank_rows=len(self),
            prediction_source="action_time",
        )

    def commit_selection(self, episode):
        for stats in self.audit["groups"]:
            if stats["m"]:
                self.groups.groups[stats["gid"]].last_selected_episode = episode

    def fit_view(self):
        fit = MCContext(
            self.pinned + self.groups.params["fit_capacity"], N_ACTIONS, strategy="fifo"
        )
        fit.data = {}
        for key in ("s", "a", "return_to_go", "row_id", "r"):
            expert = self.expert.data[key]
            if not len(self.selected):
                fit.data[key] = expert
            else:
                online = (
                    self.labels
                    if key == "return_to_go"
                    else self.online.data[key][self.selected]
                )
                fit.data[key] = np.concatenate((expert, online))
        assert len(fit) <= fit.budget and np.all(
            fit.data["row_id"][self.pinned :] >= self.pinned
        )
        return fit


class PinnedStore(Store):
    def save_checkpoint(self, context, state, probe_states, probe_q):
        version = state["context_version"]
        path = self.root / "checkpoints" / f"group-{version % 2}.pkl"
        if getattr(self, "saved_version", None) != version:
            atomic(
                path,
                lambda f: pickle.dump((context, probe_states, probe_q), f, protocol=5),
            )
            self.saved_hash = digest(path)
            self.saved_version = version
        save_json(
            self.root / "checkpoint.json",
            dict(
                state,
                identity_hash=self.identity_hash,
                context_file=str(path.relative_to(self.root)),
                context_sha256=self.saved_hash,
                context_size=len(context),
            ),
        )

    def restore(self, cfg):
        ptr = self.root / "checkpoint.json"
        if not ptr.exists():
            return None
        state = json.loads(ptr.read_text())
        path = self.root / "checkpoints" / f"group-{state['context_version'] % 2}.pkl"
        if (
            state["identity_hash"] != self.identity_hash
            or self.root / state["context_file"] != path
            or digest(path) != state["context_sha256"]
        ):
            raise RuntimeError("Pinned checkpoint identity/checksum mismatch")
        with path.open("rb") as f:
            context, s, q = pickle.load(f)
        if not (
            len(context) == state["context_size"]
            and context.pinned == cfg["initial_context_rows"]
        ):
            raise ValueError("Restored context dimensions differ from checkpoint")
        self.saved_version, self.saved_hash = (
            state["context_version"],
            state["context_sha256"],
        )
        return context, state, s, q


class PinnedFifoContext:
    def __init__(self, cfg, expert):
        self.expert = expert
        self.pinned = len(expert)
        if self.pinned != cfg["initial_context_rows"] or self.pinned >= cfg["budget"]:
            raise ValueError("Expert rows differ from the configured context capacity")
        np.testing.assert_array_equal(expert.data["row_id"], np.arange(self.pinned))
        self.online = MCContext(cfg["budget"] - self.pinned, N_ACTIONS, strategy="fifo")
        self.online.next_id = expert.next_id
        self.audit = None
        self.capacity = cfg["budget"]

    def __len__(self):
        return self.pinned + len(self.online)

    def add(self, episode, t, gamma, version):
        if (
            not np.all(t["prediction_version"] == version)
            or not np.isfinite(t["predicted_mc"]).all()
        ):
            raise ValueError(
                "FIFO behavior predictions do not match the collecting model"
            )
        np.testing.assert_array_equal(
            t["predicted_mc"], t["predictions"][np.arange(len(t["a"])), t["a"]]
        )
        return self.online.add(episode, t, gamma)

    def select(self, episode):
        self.audit = dict(
            groups=[],
            pinned_experts=self.pinned,
            total_fit_rows=len(self),
            total_bank_rows=len(self),
            online_rows=len(self.online),
            prediction_source="action_time",
            selection_mode="fifo",
        )

    def commit_selection(self, episode):
        pass

    def fit_view(self):
        fit = MCContext(self.capacity, N_ACTIONS, strategy="fifo")
        fit.data = {}
        for key in ("s", "a", "return_to_go", "row_id", "r"):
            fit.data[key] = (
                self.expert.data[key]
                if not len(self.online)
                else np.concatenate((self.expert.data[key], self.online.data[key]))
            )
        assert len(fit) <= self.capacity
        np.testing.assert_array_equal(
            fit.data["row_id"][: self.pinned], np.arange(self.pinned)
        )
        return fit
