from pathlib import Path
import hashlib
import json
import time
import numpy as np
from .identity import portable, package_hashes
from .envs import VisualEnvironment
from .assets import asset_digest
from .algorithms import make_agent
from .algorithms.group_per import STRATEGY
from .config import configure_group_per, WEIGHTED_METHODS
from .data import load_dataset, level_schedule, probe_schedule, sha256
from .storage import (
    Checkpoints,
    save_json,
    save_pickle,
    save_pending,
    read_pending,
    read_pickle,
    run_lock,
    seed_all,
    rng_state,
    restore_rng,
)


def collect(
    env: VisualEnvironment, agent, level: dict, seed: int, training: bool
) -> tuple[dict, dict]:
    state, reset_info = env.reset(level, seed)
    rows = []
    native_steps = int(reset_info.get("reset_native_steps", 0))
    horizon = env.cfg["max_steps"]
    action_seconds = 0.0
    for k in range(horizon):
        state_before = np.array(
            state, copy=True
        )  # step() may reuse the observation buffer
        action_started = time.monotonic()
        action, extra = agent.act(state, evaluation=not training)
        action_seconds += time.monotonic() - action_started
        next_state, reward, term, trunc, info = env.step(action)
        row = dict(
            s=state_before,
            a=int(action),
            r=float(reward),
            next_s=np.array(next_state, copy=True),
            terminated=bool(term),
            truncated=bool(trunc),
            **extra,
        )
        if not np.isfinite(reward) or not np.isfinite(next_state).all():
            raise ValueError("Nonfinite environment transition")
        if training:
            if env.cfg.get("context_strategy") == STRATEGY:
                if env.cfg["group_adapter"]["clock"] == "remaining":
                    row.update(decision_clock=horizon - k, decision_total=horizon)
                else:
                    row["decision_clock"] = k
            agent.observe(row)
        rows.append(row)
        native_steps += int(info.get("native_steps", 1))
        state = next_state
        if term or trunc:
            break
    if not rows or not (rows[-1]["terminated"] or rows[-1]["truncated"]):
        raise ValueError("Environment failed to terminate at its declared horizon")
    trajectory = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    summary = dict(
        level_id=level["id"],
        env_id=level.get("env_id", env.cfg.get("game")),
        success=bool(info.get("success", False)),
        reward=float(trajectory["r"].sum()),
        decisions=len(rows),
        native_steps=native_steps,
        reset_reward=float(reset_info.get("reset_reward", 0.0)),
    )
    if getattr(env, "records_frames", False):
        summary.update(env.metrics())
        summary["action_seconds"] = action_seconds
        summary["process_seed"] = level.get("process_seed", seed)
        trajectory["native_png_frames"] = list(env.frames)
        if len(env.frames) != len(rows) + 1:
            raise ValueError("Expected exactly T+1 native decision frames")
        behavior = hashlib.sha256(trajectory["a"].tobytes() + trajectory["r"].tobytes())
        for frame in env.frames:
            behavior.update(hashlib.sha256(frame).digest())
        summary["behavior_sha256"] = behavior.hexdigest()
    return trajectory, summary


def evaluate(
    env, agent, levels, seed, evidence_root=None, fingerprint=None, run_root=None
) -> dict:
    """Evaluate without changing the training RNG and reuse verified per-level evidence."""
    before = rng_state()
    # act(evaluation=True) must not touch learner memory, replay or its local RNG.
    try:
        rows = []
        for i, level in enumerate(levels):
            cached = None
            if evidence_root is not None:
                cached = evidence_root / f"{level['id']}_{seed + i}.json"
                if cached.exists():
                    saved = json.loads(cached.read_text())
                    summary = saved["record"]
                    if (
                        saved["fingerprint"] != fingerprint
                        or summary["level_id"] != level["id"]
                    ):
                        raise ValueError("Evaluation resume identity changed")
                    if summary["process_seed"] != level.get("process_seed", seed + i):
                        raise ValueError("Evaluation resume random stream changed")
                    if (
                        sha256(cached.with_suffix(".pkl"))
                        != summary["trajectory_sha256"]
                    ):
                        raise ValueError("Evaluation trajectory checksum changed")
                    rows.append(summary)
                    continue
            trajectory, summary = collect(env, agent, level, seed + i, False)
            if evidence_root is not None:
                path = evidence_root / f"{level['id']}_{seed + i}.pkl"
                summary["trajectory_sha256"] = save_pickle(
                    path, {"trajectory": trajectory, "summary": summary}
                )
                summary["trajectory_file"] = (
                    str(path.relative_to(run_root)) if run_root else path.name
                )
                if cached is not None:
                    save_json(
                        cached,
                        dict(fingerprint=fingerprint, record=summary),
                    )
            rows.append(summary)
    finally:
        restore_rng(before)
    return summarize_evaluation(rows)


def summarize_evaluation(rows):
    groups = {
        name: [r for r in rows if r["env_id"] == name]
        for name in sorted({r["env_id"] for r in rows})
    }
    by_env = {
        name: {
            "levels": len(part),
            "successes": sum(r["success"] for r in part),
            "success_rate": float(np.mean([r["success"] for r in part])),
        }
        for name, part in groups.items()
    }
    return {
        "by_env": by_env,
        "macro_success_rate": float(
            np.mean([v["success_rate"] for v in by_env.values()])
        ),
        "levels": len(rows),
        "successes": sum(r["success"] for r in rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "mean_reward": float(np.mean([r["reward"] for r in rows])),
        "context_updates": 0,
        "gradient_updates": 0,
        "records": rows,
    }


def experiment_fingerprint(cfg, dataset):
    import importlib.metadata

    code = package_hashes()
    assets = {}
    for key in ("model_path", "vision_path"):
        path = Path(cfg[key])
        if key == "vision_path":
            for name in (
                "model.safetensors",
                "config.json",
                "preprocessor_config.json",
            ):
                assets[portable(str(path / name))] = asset_digest(path / name)
        elif cfg["algorithm"] in WEIGHTED_METHODS:
            assets[portable(str(path))] = asset_digest(path)
    versions = {}
    for name in (
        "numpy",
        "torch",
        "scikit-learn",
        "tabpfn",
        "transformers",
        "stable-baselines3",
        "sb3-contrib",
    ):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    dependencies = {}
    if cfg.get("sandbox_audit"):
        dependencies["sandbox_audit"] = sha256(cfg["sandbox_audit"])
        if dependencies["sandbox_audit"] != cfg["sandbox_audit_sha256"]:
            raise ValueError("MiniGrid sandbox audit changed")
    if cfg["env"] == "jumanji":
        import jumanji
        from matplotlib import font_manager

        native_root = Path(jumanji.__file__).parent
        dependencies["jumanji_sources"] = {
            str(p.relative_to(native_root)): sha256(p)
            for p in sorted(native_root.rglob("*.py"))
        }
        font = Path(font_manager.findfont("DejaVu Sans"))
        dependencies["font"] = {"file": font.name, "sha256": sha256(font)}
        for name in ("jax", "jaxlib", "matplotlib", "pillow", "chex"):
            versions[name] = importlib.metadata.version(name)
    record = {
        "config": portable(cfg),
        "dataset": dataset["fingerprint"],
        "code": code,
        "assets": assets,
        "versions": versions,
        "dependencies": dependencies,
    }
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return digest, record


def _collect_or_resume(root, digest, episode, env, agent, level, cfg):
    """Publish trajectory evidence before the pending update that references it."""
    archive = root / "trajectories" / f"{episode:06d}.pkl"
    pending_path = root / "pending.pkl"
    pending = read_pending(pending_path) if pending_path.exists() else None
    if pending is not None and pending["fingerprint"] != digest:
        raise ValueError("Pending trajectory fingerprint changed")
    if pending is not None and pending["episode"] == episode:
        checksum = pending["trajectory_sha256"]
        saved = read_pickle(archive, checksum)
        trajectory, summary = saved["trajectory"], saved["summary"]
        if summary["level_id"] != level["id"]:
            raise ValueError("Pending level schedule mismatch")
        if "exploration_rng" in pending:
            # The committed model is already loaded. Only exploration changed during collect.
            agent.rng.bit_generator.state = pending["exploration_rng"]
        else:
            agent.load_state_dict(pending["agent"])
        restore_rng(pending["rng"])
    else:
        if pending is not None and pending["episode"] > episode:
            raise ValueError("Pending trajectory is ahead of committed state")
        trajectory, summary = collect(
            env,
            agent,
            level,
            cfg["seed"] * 100000 + episode,
            True,
        )
        checksum = save_pickle(archive, dict(trajectory=trajectory, summary=summary))
        pending = dict(
            fingerprint=digest,
            episode=episode,
            trajectory_sha256=checksum,
            rng=rng_state(),
        )
        if cfg["algorithm"] in ("VIMC", "VIMC-Pro") or cfg.get(
            "lightweight_context_pending"
        ):
            pending["exploration_rng"] = agent.rng.bit_generator.state
        else:
            pending["agent"] = getattr(agent, "checkpoint_state", agent.state_dict)()
        save_pending(pending_path, pending)
    return trajectory, summary, pending, checksum


def _update_episode(
    root,
    cfg,
    agent,
    env,
    evidence,
    trajectory,
    summary,
    checksum,
    episode,
    state,
    flush,
    elapsed,
):
    update_started = time.monotonic()
    learner_trajectory = {
        k: v for k, v in trajectory.items() if k != "native_png_frames"
    }
    update = agent.end_episode(learner_trajectory, episode, flush=flush)
    update["update_seconds"] = time.monotonic() - update_started
    if evidence:
        update["environment_seconds"] = dict(env.timings)
        update["vision_profile"] = dict(env.vision.profile)
        update["native_cache"] = dict(hits=env.cache_hits, misses=env.cache_misses)
    if cfg.get("context_strategy") == STRATEGY:
        # Keep per-group tables out of the cumulative checkpoint history.
        details = root / "group_audits" / f"{episode:06d}.json"
        save_json(details, update, compact=True)
        update = {
            k: v for k, v in update.items() if k not in ("groups", "selected_ids")
        }
        update["audit_file"] = str(details.relative_to(root))
    record = dict(
        summary, episode=episode + 1, update=update, trajectory_sha256=checksum
    )
    save_json(root / "history" / f"{episode:06d}.json", record, compact=True)
    state = dict(
        episode=episode + 1,
        rng=rng_state(),
        decisions=state["decisions"] + summary["decisions"],
        elapsed=elapsed(),
    )
    return state, record, update


class EpisodeCheckpoints:
    """Commit metadata each episode and replay at most 15 context fits after a restart."""

    interval = 16

    def __init__(self, store, agent, cfg):
        from .algorithms.context import ContextAgent

        self.store = store
        self.agent = agent
        self.incremental = type(agent) is ContextAgent and cfg["algorithm"] in (
            "VIMC",
            "VIMC-Pro",
        )
        self.base = None
        self.updates = []

    def save(self, state, pending=None, flush=False):
        episode = state["episode"]
        snapshot = getattr(self.agent, "checkpoint_state", self.agent.state_dict)
        if not self.incremental:
            self.store.save(dict(state, agent=snapshot()))
            return
        if episode % self.interval == 0:
            name = f"context-{episode // self.interval % 2}.pkl"
            digest = save_pickle(self.store.root / name, snapshot())
            self.base = dict(file=name, digest=digest)
            self.updates = []
        else:
            self.updates.append(
                dict(
                    episode=episode - 1,
                    digest=pending["trajectory_sha256"],
                    exploration_rng=pending["exploration_rng"],
                    rng=pending["rng"],
                    flush=flush,
                )
            )
        self.store.save(dict(state, base=self.base, updates=self.updates))

    def restore(self, state):
        if not self.incremental:
            self.agent.load_state_dict(state.pop("agent"))
            return
        self.base = state.pop("base")
        self.updates = state.pop("updates")
        self.agent.load_state_dict(
            read_pickle(self.store.root / self.base["file"], self.base["digest"])
        )
        for update in self.updates:
            episode = update["episode"]
            archive = self.store.root / "trajectories" / f"{episode:06d}.pkl"
            rows = read_pickle(archive, update["digest"])["trajectory"]
            rows.pop("native_png_frames", None)
            self.agent.rng.bit_generator.state = update["exploration_rng"]
            restore_rng(update["rng"])
            self.agent.end_episode(rows, episode, flush=update["flush"])


def run(
    cfg,
    output,
    env_factory=None,
    agent_factory=make_agent,
    dataset=None,
    fingerprint_record=None,
):
    """Train or resume one discrete experiment and return its final evaluation receipt."""
    if cfg.get("context_strategy") == STRATEGY:
        # Programmatic callers must fingerprint the same resolved contract as the CLI.
        cfg = configure_group_per(dict(cfg))
    if env_factory is None:
        if cfg["env"] == "jumanji":
            from .envs.jumanji import JumanjiVisual

            env_factory = JumanjiVisual
        elif cfg["env"] == "minigrid":
            from .envs.minigrid import MiniGridVisual

            env_factory = MiniGridVisual
        else:
            raise ValueError("Unknown environment")
    root = Path(output)
    dataset = dataset or load_dataset(cfg["dataset"], cfg.get("dataset_sha256"))
    if cfg.get("dataset_sha256") and cfg["dataset_sha256"] != dataset["fingerprint"]:
        raise ValueError("Dataset version differs from the frozen configuration")
    digest, record = fingerprint_record or experiment_fingerprint(cfg, dataset)
    with run_lock(root):
        store = Checkpoints(root, digest)
        if (root / "DONE.json").exists():
            done = json.loads((root / "DONE.json").read_text())
            if done["fingerprint"] != digest:
                raise ValueError("Completed run has different configuration")
            return done
        state = store.load()
        resuming = state is not None
        if state is None and (root / "run.json").exists():
            old = json.loads((root / "run.json").read_text())
            if old["fingerprint"] != digest:
                raise ValueError(
                    "Run directory already belongs to a different experiment"
                )
        save_json(root / "run.json", dict(record, fingerprint=digest))
        seed_all(cfg["seed"])
        agent = agent_factory(cfg)
        if hasattr(agent, "bind_storage"):
            agent.bind_storage(root)
        checkpoints = EpisodeCheckpoints(store, agent, cfg)
        if state is not None:
            checkpoints.restore(state)
            restore_rng(state["rng"])
        else:
            state = dict(episode=0, rng=rng_state(), decisions=0, elapsed=0.0)
            checkpoints.save(state)
        schedule = level_schedule(dataset["train"], cfg["episodes"], cfg["seed"])
        probe = (
            probe_schedule(dataset["train"], cfg["probe_levels"], cfg["seed"])
            if cfg["eval_every"]
            else []
        )
        env = env_factory(cfg)
        evidence = (
            root / "evaluation_trajectories"
            if getattr(env, "records_frames", False)
            else None
        )
        if resuming:
            restore_rng(state["rng"])
        started = time.monotonic()
        base_elapsed = state["elapsed"]

        def elapsed():
            return base_elapsed + time.monotonic() - started

        try:
            _train(
                cfg,
                root,
                digest,
                env,
                agent,
                evidence,
                schedule,
                probe,
                state,
                checkpoints,
                elapsed,
            )
            if cfg["eval_every"] and cfg["episodes"] % cfg["eval_every"] == 0:
                _probe(root, cfg["episodes"], env, agent, probe, evidence, digest)
            for split in cfg.get("final_splits", ("train", "test")):
                path = root / "evaluations" / f"final_{split}.json"
                if not path.exists():
                    save_json(
                        path,
                        evaluate(
                            env,
                            agent,
                            dataset[split][: cfg.get("evaluation_levels")],
                            2000000000 if split == "test" else 1000000000,
                            evidence / f"final_{split}" if evidence else None,
                            digest,
                            root,
                        ),
                    )
            final = json.loads((root / "evaluations/final_test.json").read_text())
            done = dict(
                fingerprint=digest,
                episodes=cfg["episodes"],
                test_success_rate=final["success_rate"],
                elapsed_seconds=base_elapsed + time.monotonic() - started,
            )
        finally:
            env.close()
        save_json(root / "DONE.json", done)
        save_json(root / "progress.json", dict(done, phase="complete"))
        return done


def _train(
    cfg,
    root,
    digest,
    env,
    agent,
    evidence,
    schedule,
    probe,
    state,
    checkpoints,
    elapsed,
):
    """Advance committed episodes, recovering any staged rollout first."""
    for episode in range(state["episode"], cfg["episodes"]):
        # Recover a due evaluation if the process stopped just after checkpoint commit.
        if cfg["eval_every"] and episode and episode % cfg["eval_every"] == 0:
            _probe(root, episode, env, agent, probe, evidence, digest)
        trajectory, summary, pending, checksum = _collect_or_resume(
            root, digest, episode, env, agent, schedule[episode], cfg
        )
        flush = (
            bool(cfg["eval_every"] and (episode + 1) % cfg["eval_every"] == 0)
            or episode + 1 == cfg["episodes"]
        )
        state, record, update = _update_episode(
            root,
            cfg,
            agent,
            env,
            evidence,
            trajectory,
            summary,
            checksum,
            episode,
            state,
            flush,
            elapsed,
        )
        checkpoint_started = time.monotonic()
        checkpoints.save(state, pending, flush)
        (root / "pending.pkl").unlink(missing_ok=True)
        save_json(
            root / "progress.json",
            {
                "phase": "training",
                "completed_episodes": episode + 1,
                "decisions": state["decisions"],
                "elapsed_seconds": state["elapsed"],
                "last_episode": record,
                "checkpoint_seconds": time.monotonic() - checkpoint_started,
            },
        )
        print(
            json.dumps(
                {
                    "episode": episode + 1,
                    "algorithm": cfg["algorithm"],
                    "reward": summary["reward"],
                    "success": summary["success"],
                    "update": update,
                }
            ),
            flush=True,
        )


def _probe(root, episode, env, agent, levels, evidence, digest):
    path = root / "evaluations" / f"train_probe_{episode:06d}.json"
    if not path.exists():
        folder = evidence / f"train_probe_{episode:06d}" if evidence else None
        save_json(path, evaluate(env, agent, levels, 1000000000, folder, digest, root))
