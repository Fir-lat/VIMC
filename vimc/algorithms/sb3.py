from copy import deepcopy
import io
import numpy as np
import torch
import gymnasium as gym
from .base import Agent
from .replay_storage import ReplayStorage


class SpacesOnly(gym.Env):
    def __init__(self, cfg):
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, (cfg["features"],), np.float32
        )
        self.action_space = gym.spaces.Discrete(cfg["actions"])

    def reset(self, **kwargs):
        raise RuntimeError("Only the shared runner may collect trajectories")

    def step(self, action):
        raise RuntimeError("Only the shared runner may collect trajectories")


class SB3Agent(ReplayStorage, Agent):
    def __init__(self, cfg):
        from stable_baselines3 import DQN, PPO
        from sb3_contrib import TRPO
        from stable_baselines3.common.logger import configure

        self.cfg = cfg
        self.name = cfg["algorithm"]
        self.env = SpacesOnly(cfg)
        self.cls = {"dqn": DQN, "ppo": PPO, "trpo": TRPO}[self.name]
        common = dict(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=cfg["learning_rate"],
            gamma=cfg["gamma"],
            seed=cfg["seed"],
            device=cfg["optimizer_device"],
            verbose=0,
        )
        if self.name == "dqn":
            self.model = DQN(
                **common,
                buffer_size=cfg["buffer_size"],
                learning_starts=cfg["learning_starts"],
                batch_size=cfg["batch_size"],
                train_freq=cfg["train_freq"],
                gradient_steps=cfg["gradient_steps"],
                target_update_interval=cfg["target_update_interval"],
                exploration_fraction=cfg["exploration_fraction"],
                exploration_initial_eps=cfg.get("exploration_initial_eps", 1.0),
                exploration_final_eps=cfg.get("exploration_final_eps", 0.05),
                max_grad_norm=10.0,
                policy_kwargs=dict(net_arch=cfg["hidden"]),
                replay_buffer_kwargs=dict(handle_timeout_termination=False),
            )
            self.model.exploration_rate = cfg.get("exploration_initial_eps", 1.0)
        else:
            common.update(
                n_steps=cfg["rollout_steps"]
                if cfg.get("rollout_steps")
                else cfg["rollout_episodes"] * cfg["max_steps"],
                batch_size=cfg["batch_size"],
                gae_lambda=cfg["gae_lambda"],
                policy_kwargs=dict(
                    net_arch=dict(pi=cfg["hidden"], vf=cfg["hidden"]),
                    activation_fn=torch.nn.Tanh,
                ),
            )
            if self.name == "ppo":
                self.model = PPO(
                    **common,
                    n_epochs=cfg["n_epochs"],
                    clip_range=cfg["clip_range"],
                    ent_coef=cfg["ent_coef"],
                    vf_coef=cfg.get("vf_coef", 0.5),
                    max_grad_norm=0.5,
                )
            else:
                self.model = TRPO(
                    **common,
                    target_kl=cfg["target_kl"],
                    cg_max_steps=cfg.get("cg_max_steps", 15),
                    cg_damping=cfg.get("cg_damping", 0.1),
                    n_critic_updates=cfg.get("n_critic_updates", 10),
                )
        self.model.set_logger(configure(folder=None, format_strings=[]))
        self.pending = []
        self.step_pending = []
        self.next_episode_start = True
        self.last_step_metrics = {}
        self.updates = self.episodes = 0

    @torch.no_grad()
    def act(self, state, evaluation=False):
        if (
            self.name == "dqn"
            and not evaluation
            and not self.cfg.get("expert")  # Donkey begins with expert replay.
            and self.model.num_timesteps < self.cfg["learning_starts"]
        ):
            return int(self.model.action_space.sample()), {}
        if self.name == "dqn" or evaluation:
            action, _ = self.model.predict(state, deterministic=evaluation)
            return int(action), {}
        self.model.policy.set_training_mode(False)
        action, value, logp = self.model.policy(
            torch.as_tensor(state[None], dtype=torch.float32, device=self.model.device)
        )
        return int(action.item()), {
            "value": float(value.item()),
            "log_prob": float(logp.item()),
        }

    def observe(self, transition):
        self.model.num_timesteps += 1
        total = self.cfg["episodes"] * self.cfg["max_steps"]
        self.model._update_current_progress_remaining(self.model.num_timesteps, total)
        if self.name == "dqn":
            t = transition
            self.model.replay_buffer.add(
                t["s"][None],
                t["next_s"][None],
                np.array([t["a"]]),
                np.array([t["r"]]),
                np.array([t["terminated"] or t["truncated"]]),
                [{}],
            )
            self.model._on_step()
            if (
                self.model.num_timesteps
                >= self.cfg["learning_starts"] + (0 if self.cfg.get("expert") else 1)
                and self.model.num_timesteps % self.cfg["train_freq"] == 0
            ):
                self.model.train(
                    gradient_steps=self.cfg["gradient_steps"],
                    batch_size=self.cfg["batch_size"],
                )
                self.updates += self.cfg["gradient_steps"]
        elif self.cfg.get("rollout_steps"):
            t = deepcopy(transition)
            t["episode_start"] = self.next_episode_start
            self.next_episode_start = bool(t["terminated"] or t["truncated"])
            self.step_pending.append(t)
            if len(self.step_pending) == self.cfg["rollout_steps"]:
                self._train_steps()

    def end_episode(self, trajectory, episode, flush=False):
        self.episodes = episode + 1
        if self.name == "dqn":
            return {
                "updates": self.updates,
                "replay_size": self.model.replay_buffer.size(),
            }
        if self.cfg.get("rollout_steps"):
            tail_skipped = 0
            if flush and len(self.step_pending) >= 2:
                self._train_steps()
            elif flush and self.step_pending:
                tail_skipped = len(self.step_pending)
                self.step_pending.clear()
            return dict(
                updates=self.updates,
                pending_transitions=len(self.step_pending),
                tail_skipped=tail_skipped,
                metrics=self.last_step_metrics,
            )
        from stable_baselines3.common.buffers import RolloutBuffer

        self.pending.append(deepcopy(trajectory))
        if len(self.pending) < self.cfg["rollout_episodes"] and not flush:
            return {"pending_episodes": len(self.pending), "updates": self.updates}
        count = sum(len(t["r"]) for t in self.pending)
        if count < 2:
            raise ValueError("On-policy batch contains fewer than two samples")
        buffer = RolloutBuffer(
            count,
            self.env.observation_space,
            self.env.action_space,
            device=self.model.device,
            gamma=self.cfg["gamma"],
            gae_lambda=self.cfg["gae_lambda"],
            n_envs=1,
        )
        for t in self.pending:
            if not (t["terminated"][-1] or t["truncated"][-1]):
                raise ValueError("GAE requires complete finite-horizon episodes")
            for i in range(len(t["r"])):
                buffer.add(
                    t["s"][i][None],
                    np.array([t["a"][i]]),
                    np.array([t["r"][i]]),
                    np.array([i == 0]),
                    torch.tensor([t["value"][i]], device=self.model.device),
                    torch.tensor([t["log_prob"][i]], device=self.model.device),
                )
        buffer.compute_returns_and_advantage(
            last_values=torch.zeros(1, device=self.model.device), dones=np.array([True])
        )
        self.model.rollout_buffer = buffer
        self.model.train()
        self.updates += 1
        self.pending.clear()
        metrics = {
            k: float(v)
            for k, v in self.model.logger.name_to_value.items()
            if isinstance(v, (float, int, np.number))
        }
        # Explained variance is undefined for a constant target, which is legitimate
        # in sparse-reward games; it is a diagnostic, not an optimization failure.
        for key in metrics:
            if key.endswith("explained_variance") and np.isnan(metrics[key]):
                metrics[key] = None
        if not all(v is None or np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(metrics)
        if not all(torch.isfinite(p).all() for p in self.model.policy.parameters()):
            raise FloatingPointError("Nonfinite on-policy parameters")
        return {"updates": self.updates, "batch_transitions": count, "metrics": metrics}

    def _train_steps(self):
        from stable_baselines3.common.buffers import RolloutBuffer

        rows = self.step_pending
        count = len(rows)
        if count < 2:
            raise ValueError("On-policy training requires two transitions")
        buffer = RolloutBuffer(
            count,
            self.env.observation_space,
            self.env.action_space,
            device=self.model.device,
            gamma=self.cfg["gamma"],
            gae_lambda=self.cfg["gae_lambda"],
            n_envs=1,
        )
        for t in rows:
            buffer.add(
                t["s"][None],
                np.array([t["a"]]),
                np.array([t["r"]]),
                np.array([t["episode_start"]]),
                torch.tensor([t["value"]], device=self.model.device),
                torch.tensor([t["log_prob"]], device=self.model.device),
            )
        terminal = bool(rows[-1]["terminated"] or rows[-1]["truncated"])
        with torch.no_grad():
            next_value = (
                torch.zeros(1, device=self.model.device)
                if terminal
                else self.model.policy.predict_values(
                    torch.as_tensor(
                        rows[-1]["next_s"][None],
                        dtype=torch.float32,
                        device=self.model.device,
                    )
                ).flatten()
            )
        buffer.compute_returns_and_advantage(
            last_values=next_value, dones=np.array([terminal])
        )
        self.model.rollout_buffer = buffer
        self.model.batch_size = min(self.cfg["batch_size"], count)
        self.model.train()
        self.updates += 1
        self.step_pending.clear()
        metrics = {
            k: float(v)
            for k, v in self.model.logger.name_to_value.items()
            if isinstance(v, (float, int, np.number))
        }
        for k, v in metrics.items():
            if k.endswith("explained_variance") and np.isnan(v):
                metrics[k] = None
        if not all(v is None or np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(metrics)
        if not all(torch.isfinite(p).all() for p in self.model.policy.parameters()):
            raise FloatingPointError("Nonfinite on-policy parameters")
        self.last_step_metrics = dict(
            metrics, batch_transitions=count, terminal_boundary=terminal
        )

    def _snapshot(self, persistent=False):
        output = io.BytesIO()
        self.model.save(output)
        replay = None
        if self.name == "dqn":
            b = self.model.replay_buffer
            n = b.buffer_size if b.full else b.pos
            arrays = {
                k: getattr(b, k)
                for k in (
                    "observations",
                    "next_observations",
                    "actions",
                    "rewards",
                    "dones",
                    "timeouts",
                )
            }
            if persistent and not b.full:
                replay = self.persist_replay(arrays, n, dict(pos=b.pos, full=b.full))
            if replay is None:
                replay = {k: v[:n].copy() for k, v in arrays.items()}
                replay.update(pos=b.pos, full=b.full)
        return dict(
            model=output.getvalue(),
            replay=replay,
            pending=deepcopy(self.pending),
            step_pending=deepcopy(self.step_pending),
            next_episode_start=self.next_episode_start,
            last_step_metrics=deepcopy(self.last_step_metrics),
            updates=self.updates,
            episodes=self.episodes,
            action_rng=deepcopy(self.model.action_space.np_random.bit_generator.state),
        )

    def state_dict(self):
        return self._snapshot()

    def checkpoint_state(self):
        return self._snapshot(persistent=self.cfg.get("incremental_replay", False))

    def load_state_dict(self, state):
        from stable_baselines3.common.logger import configure

        self.model = self.cls.load(
            io.BytesIO(state["model"]),
            env=self.env,
            device=self.cfg["optimizer_device"],
        )
        self.model.set_logger(configure(folder=None, format_strings=[]))
        if self.name == "dqn":
            b = self.model.replay_buffer
            replay = state["replay"]
            if replay.get("external_replay"):
                arrays = {
                    k: getattr(b, k)
                    for k in (
                        "observations",
                        "next_observations",
                        "actions",
                        "rewards",
                        "dones",
                        "timeouts",
                    )
                }
                metadata = self.restore_replay(replay, arrays)
                b.pos, b.full = metadata["pos"], metadata["full"]
            else:
                for k, v in replay.items():
                    if k in ("pos", "full"):
                        setattr(b, k, v)
                    else:
                        getattr(b, k)[: len(v)] = v
        self.model.action_space.np_random.bit_generator.state = deepcopy(
            state["action_rng"]
        )
        self.pending = deepcopy(state["pending"])
        self.step_pending = deepcopy(state["step_pending"])
        self.next_episode_start = state["next_episode_start"]
        self.last_step_metrics = deepcopy(state["last_step_metrics"])
        self.updates, self.episodes = state["updates"], state["episodes"]
