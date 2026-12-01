from copy import deepcopy
import numpy as np
from .base import Agent
from .replay_storage import ReplayStorage
from .rainbow_core import RainbowAgent, Replay, NStep


class RainbowAdapter(ReplayStorage, Agent):
    def __init__(self, cfg):
        self.cfg = dict(cfg, max_decisions=cfg["episodes"] * cfg["max_steps"])
        self.agent = RainbowAgent(self.cfg, cfg["optimizer_device"])
        self.replay = Replay(cfg["buffer_size"], cfg["features"], cfg["alpha"])
        self.nstep = NStep(cfg["n_step"], cfg["gamma"])
        self.rng = np.random.default_rng(cfg["seed"])
        self.steps = self.episodes = 0
        self.last_metrics = {}

    def act(self, state, evaluation=False):
        return self.agent.act(
            state,
            evaluation=evaluation,
            resample=self.steps % self.cfg["train_freq"] == 0,
        ), {}

    def observe(self, t):
        self.steps += 1
        for item in self.nstep.append(
            t["s"], t["a"], t["r"], t["next_s"], t["terminated"] or t["truncated"]
        ):
            self.replay.add(item)
        if (
            self.replay.size
            and self.steps >= self.cfg["learning_starts"]
            and self.steps % self.cfg["train_freq"] == 0
        ):
            self.last_metrics = self.agent.learn(self.replay, self.rng, self.steps)
        if self.steps % self.cfg["target_update_interval"] == 0:
            self.agent.sync_target()

    def end_episode(self, trajectory, episode, flush=False):
        if self.nstep.pending:
            raise AssertionError("n-step targets crossed an episode boundary")
        self.episodes = episode + 1
        return {
            "updates": self.agent.updates,
            "replay_size": self.replay.size,
            "metrics": self.last_metrics,
        }

    def _snapshot(self, persistent=False):
        n = self.replay.size
        arrays = {k: getattr(self.replay, k) for k in ("s", "ns", "a", "r", "discount")}
        replay = None
        if persistent and self.replay.seen < self.replay.capacity:
            replay = self.persist_replay(arrays, n, self.replay.metadata())
        if replay is None:
            replay = {k: v[:n].copy() for k, v in arrays.items()}
            replay["metadata"] = self.replay.metadata()
        return deepcopy(
            dict(
                agent=self.agent.state_dict(),
                replay=replay,
                nstep=list(self.nstep.pending),
                rng=self.rng.bit_generator.state,
                steps=self.steps,
                episodes=self.episodes,
                metrics=self.last_metrics,
            )
        )

    def state_dict(self):
        return self._snapshot()

    def checkpoint_state(self):
        return self._snapshot(persistent=self.cfg.get("incremental_replay", False))

    def load_state_dict(self, state):
        self.agent.load_state_dict(state["agent"])
        replay = state["replay"]
        if replay.get("external_replay"):
            meta = self.restore_replay(
                replay,
                {k: getattr(self.replay, k) for k in ("s", "ns", "a", "r", "discount")},
            )
        else:
            for k in ("s", "ns", "a", "r", "discount"):
                getattr(self.replay, k)[: len(replay[k])] = replay[k]
            meta = replay["metadata"]
        self.replay.size, self.replay.position, self.replay.seen = (
            meta["size"],
            meta["position"],
            meta["seen"],
        )
        self.replay.restore_metadata(meta)
        self.nstep.pending.clear()
        self.nstep.pending.extend(deepcopy(state["nstep"]))
        self.rng.bit_generator.state = deepcopy(state["rng"])
        self.steps, self.episodes = state["steps"], state["episodes"]
        self.last_metrics = deepcopy(state["metrics"])
