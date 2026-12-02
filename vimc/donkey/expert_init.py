import json
from pathlib import Path
import numpy as np
import torch
from ..algorithms import VIMC, VIMC_PRO
from ..algorithms.base import returns_to_go
from .environment_contract import verify_config
from .rewards import reward_spec


from ..identity import sha256 as digest


def load_experts(cfg):
    verify_config(cfg)
    spec = cfg["expert"]
    path = Path(spec["manifest"])
    if digest(path) != spec["manifest_sha256"]:
        raise ValueError("Expert manifest checksum mismatch")
    manifest = json.loads(path.read_text())
    if (
        manifest["environment"] != cfg["environment"]
        or manifest["reward"] != reward_spec(cfg["reward_family"])
        or manifest["gamma"] != cfg["gamma"]
    ):
        raise ValueError("Expert environment/reward/gamma mismatch")
    if (
        manifest["rows"] != spec["rows"]
        or manifest["source_count"] != spec["episodes"]
        or len(manifest["episodes"]) != spec["episodes"]
    ):
        raise ValueError("Incomplete expert set")
    result = []
    for i, item in enumerate(manifest["episodes"]):
        if (
            item["episode_id"] != i
            or item["context_episode_id"] != i - spec["episodes"]
        ):
            raise ValueError("Expert order changed")
        trajectory_path = path.parent / item["file"]
        if not item["success"] or item["environment_id"] != cfg["environment"]["id"]:
            raise ValueError("Invalid expert provenance")
        if digest(trajectory_path) != item["sha256"]:
            raise ValueError("Expert trajectory checksum mismatch")
        with np.load(trajectory_path, allow_pickle=False) as data:
            t = {
                k: data[k].copy()
                for k in (
                    "s",
                    "a",
                    "r",
                    "next_s",
                    "terminated",
                    "truncated",
                    "step",
                    "shaped_r",
                    "raw_r",
                )
            }
            np.testing.assert_allclose(
                data["return_to_go"],
                returns_to_go(t["r"], cfg["gamma"]),
                rtol=0,
                atol=1e-10,
            )
        n = len(t["a"])
        if (
            n != item["steps"]
            or t["s"].shape != (n, cfg["features"])
            or t["next_s"].shape != t["s"].shape
        ):
            raise ValueError("Expert feature shape mismatch")
        if (
            not all(np.isfinite(v).all() for v in t.values())
            or np.any(t["a"] < 0)
            or np.any(t["a"] >= cfg["actions"])
        ):
            raise ValueError("Invalid expert values")
        done = t["terminated"] | t["truncated"]
        if done[:-1].any() or not done[-1]:
            raise ValueError("Invalid expert boundaries")
        np.testing.assert_array_equal(t["next_s"][:-1], t["s"][1:])
        result.append(t)
    if sum(len(t["a"]) for t in result) != spec["rows"]:
        raise ValueError("Expert rows missing")
    if cfg.get("profile") == "smoke" and cfg["algorithm"] in (
        "icr_nd",
        VIMC,
        VIMC_PRO,
    ):
        return [{key: value[-2:] for key, value in t.items()} for t in result]
    return result


def initialize_experts(agent, cfg):
    trajectories = load_experts(cfg)
    name = cfg["algorithm"]
    receipt = dict(
        algorithm=name,
        manifest_sha256=cfg["expert"]["manifest_sha256"],
        rows=sum(len(t["a"]) for t in trajectories),
        episodes=len(trajectories),
        online_steps=0,
    )
    if name in ("icr_nd", "extratrees_mc"):
        receipt.update(
            mode="fqi" if name.startswith("icr_") else "mc",
            update=agent.initialize_experts(trajectories),
        )
    elif name == "knn_td":
        receipt.update(
            mode="expert_mc_prototypes_then_online_td",
            update=agent.initialize_experts(trajectories),
        )
    elif name == "dqn":
        if agent.model.replay_buffer.size():
            raise ValueError("Replay is not empty")
        b = agent.model.replay_buffer
        if b.buffer_size < receipt["rows"]:
            raise ValueError("Replay cannot hold experts")
        for t in trajectories:
            for i in range(len(t["a"])):
                b.add(
                    t["s"][i : i + 1],
                    t["next_s"][i : i + 1],
                    t["a"][i : i + 1],
                    t["r"][i : i + 1],
                    (t["terminated"] | t["truncated"])[i : i + 1],
                    [{}],
                )
        receipt.update(mode="replay", replay_size=b.size(), updates=agent.updates)
    elif name == "rainbow":
        if agent.replay.size or agent.nstep.pending:
            raise ValueError("Replay is not empty")
        if cfg["buffer_size"] < receipt["rows"]:
            raise ValueError("Replay cannot hold experts")
        for t in trajectories:
            for i in range(len(t["a"])):
                for item in agent.nstep.append(
                    t["s"][i],
                    t["a"][i],
                    t["r"][i],
                    t["next_s"][i],
                    bool(t["terminated"][i] or t["truncated"][i]),
                ):
                    agent.replay.add(item)
            if agent.nstep.pending:
                raise ValueError("Expert n-step crossed episode boundary")
        receipt.update(
            mode="nstep_replay",
            replay_size=agent.replay.size,
            updates=agent.agent.updates,
        )
    elif name in ("ppo", "trpo"):
        if agent.model.num_timesteps or agent.pending:
            raise ValueError("Policy is not fresh")
        spec = cfg["expert"]
        policy = agent.model.policy
        device = agent.model.device
        x = torch.as_tensor(
            np.concatenate([t["s"] for t in trajectories]),
            device=device,
            dtype=torch.float32,
        )
        y = torch.as_tensor(
            np.concatenate([t["a"] for t in trajectories]),
            device=device,
            dtype=torch.long,
        )
        params = list(policy.mlp_extractor.policy_net.parameters()) + list(
            policy.action_net.parameters()
        )
        optimizer = torch.optim.Adam(params, lr=spec["bc_learning_rate"])

        def metrics():
            with torch.no_grad():
                d = policy.get_distribution(x).distribution
                return dict(
                    loss=float(-d.log_prob(y).mean()),
                    accuracy=float((d.logits.argmax(1) == y).float().mean()),
                )

        policy.set_training_mode(True)
        before = metrics()
        updates = 0
        for epoch in range(spec["bc_epochs"]):
            order = torch.randperm(len(y), device=device)
            for ids in order.split(spec["bc_batch_size"]):
                loss = -policy.get_distribution(x[ids]).log_prob(y[ids]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite BC loss")
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                updates += 1
        after = metrics()
        policy.set_training_mode(False)
        receipt.update(
            mode="bc",
            bc_epochs=spec["bc_epochs"],
            bc_updates=updates,
            before=before,
            after=after,
        )
    else:
        raise ValueError(name)
    return receipt
