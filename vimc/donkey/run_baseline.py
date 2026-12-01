import hashlib
import json
import time
import tarfile
from pathlib import Path
from io import BytesIO
import numpy as np
from ..algorithms import make_agent
from .expert_init import initialize_experts
from ..storage import (
    Checkpoints,
    save_json,
    save_pickle,
    read_pickle,
    save_pending,
    read_pending,
    run_lock,
    seed_all,
    rng_state,
    restore_rng,
)
from .donkey_env import DonkeyEnv
from .storage import digest


def collect(env, agent, seed, training, folder, episode=None, heartbeat=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    state = env.reset(seed, episode)
    rows = []
    audits = []
    started = time.monotonic()

    def frame(archive, raw, index):
        member = tarfile.TarInfo(f"{index:04d}.jpg")
        member.size = len(raw)
        archive.addfile(member, BytesIO(raw))

    try:
        with tarfile.open(folder / "frames.tar", "w") as archive:
            for step in range(1000):
                frame(archive, env.raw, step)
                action, extra = agent.act(state, evaluation=not training)
                ns, reward, term, trunc, details = env.step(action)
                row = dict(
                    s=state.copy(),
                    next_s=ns.copy(),
                    a=action,
                    r=reward,
                    terminated=term,
                    truncated=trunc,
                    **extra,
                )
                if not np.isfinite(ns).all() or not np.isfinite(reward):
                    raise ValueError("Nonfinite transition")
                if training:
                    agent.observe(row)
                rows.append(row)
                audits.append(details)
                state = ns
                if heartbeat and (step + 1) % 50 == 0:
                    heartbeat(step + 1)
                if term or trunc:
                    frame(archive, env.raw, step + 1)
                    break
        if not rows or not (rows[-1]["terminated"] or rows[-1]["truncated"]):
            raise RuntimeError("Incomplete trajectory")
        trajectory = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
        info = audits[-1]["info"]
        summary = dict(
            reset_seed=seed,
            decisions=len(rows),
            reward=float(trajectory["r"].sum()),
            original_return=float(sum(x["info"]["reward"] for x in audits)),
            success=bool(info["success"]),
            max_progress=float(info["progress"]),
            collision=info["collision"] != "none",
            out_of_track=bool(info["out_of_track"]),
            stall_events=env.stall_events,
            termination_reason=info["termination_reason"],
            simulated_seconds=float(
                sum(x["info"]["simulated_seconds"] for x in audits)
            ),
            wall_seconds=time.monotonic() - started,
        )
        save_json(
            folder / "audit.json",
            dict(reset=env.reset_info, track=env.track, steps=audits),
        )
        checksum = save_pickle(
            folder / "trajectory.pkl", dict(trajectory=trajectory, summary=summary)
        )
        summary["trajectory_sha256"] = checksum
        summary["frames_sha256"] = digest(folder / "frames.tar")
        save_json(folder / "summary.json", summary)
        return trajectory, summary
    except BaseException:
        (folder / "frames.tar").unlink(missing_ok=True)
        raise
    finally:
        if not env.reuse_player:
            env.close()


def evaluate(env, agent, seeds, folder):
    before = rng_state()
    records = []
    try:
        for seed in seeds:
            path = folder / str(seed) / "summary.json"
            if path.exists():
                record = json.loads(path.read_text())
                if (
                    record["reset_seed"] != seed
                    or digest(path.parent / "frames.tar") != record["frames_sha256"]
                    or digest(path.parent / "trajectory.pkl")
                    != record["trajectory_sha256"]
                ):
                    raise ValueError(
                        f"Evaluation identity or checksum changed at {path}"
                    )
            else:
                record = collect(env, agent, seed, False, folder / str(seed))[1]
            records.append(record)
    finally:
        restore_rng(before)
    return dict(
        episodes=len(records),
        seeds=seeds,
        success_rate=float(np.mean([r["success"] for r in records])),
        mean_max_progress=float(np.mean([r["max_progress"] for r in records])),
        mean_return=float(np.mean([r["reward"] for r in records])),
        stall_rate=float(np.mean([r["stall_events"] > 0 for r in records])),
        mean_decisions=float(np.mean([r["decisions"] for r in records])),
        records=records,
    )


def training_trajectory(root, env, agent, cfg, fingerprint, episode, status):
    """Recover a verified rollout or stage a new one before updating the learner."""
    pending_path = root / "pending.pkl"
    pending = read_pending(pending_path) if pending_path.exists() else None
    if pending is not None and pending["fingerprint"] != fingerprint:
        raise ValueError("Pending fingerprint changed")
    if pending is not None and pending["episode"] == episode:
        agent.load_state_dict(pending["agent"])
        restore_rng(pending["rng"])
        summary = pending["summary"]
        archive = root / "trajectories" / f"{episode:04d}" / "trajectory.pkl"
        trajectory = read_pickle(archive, summary["trajectory_sha256"])["trajectory"]
    else:
        if pending is not None and pending["episode"] > episode:
            raise ValueError("Pending episode is ahead of checkpoint")
        trajectory, summary = collect(
            env,
            agent,
            cfg["seed"] * 100000 + episode,
            True,
            root / "trajectories" / f"{episode:04d}",
            episode,
            heartbeat=lambda step: status("rollout", episode=episode, step=step),
        )
        save_pending(
            pending_path,
            dict(
                fingerprint=fingerprint,
                episode=episode,
                summary=summary,
                agent=getattr(agent, "checkpoint_state", agent.state_dict)(),
                rng=rng_state(),
            ),
        )
    return trajectory, summary


def run(cfg: dict, args) -> None:
    """Resume an expert-initialized single-lane learner and commit its final evaluation."""
    root = args.output
    from .environment_contract import training_identity

    identity = training_identity(cfg, cfg["environment"]["simulator_sha256"])
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    with run_lock(root):
        store = Checkpoints(root, fingerprint)
        saved = store.load()
        if (root / "DONE.json").exists():
            if (
                json.loads((root / "DONE.json").read_text())["fingerprint"]
                != fingerprint
            ):
                raise ValueError("Completed identity changed")
            return
        save_json(root / "run.json", dict(identity, fingerprint=fingerprint))
        seed_all(cfg["seed"])
        agent = make_agent(cfg)
        if hasattr(agent, "bind_storage"):
            agent.bind_storage(root)
        snapshot = getattr(agent, "checkpoint_state", agent.state_dict)
        if saved is not None:
            agent.load_state_dict(saved["agent"])
            restore_rng(saved["rng"])
        else:
            receipt = initialize_experts(agent, cfg)
            save_json(root / "expert_initialization.json", receipt)
            saved = dict(
                episode=0, agent=snapshot(), rng=rng_state(), history=[], elapsed=0.0
            )
            store.save(saved)
        start = time.monotonic()
        base = saved["elapsed"]
        env = DonkeyEnv(
            cfg,
            args.simulator,
            args.native,
            args.vision,
            args.work,
            args.lane,
            device=cfg["device"],
        )
        restore_rng(saved["rng"])

        def status(phase, **fields):
            record = dict(
                phase=phase,
                time=time.time(),
                algorithm=cfg["algorithm"],
                reward_family=cfg["reward_family"],
                completed_episodes=saved["episode"],
                elapsed_seconds=base + time.monotonic() - start,
                **fields,
            )
            save_json(root / "progress.json", record)
            print(json.dumps(record), flush=True)

        def evaluation(n, final=False):
            path = root / "evaluations" / f"{n:04d}.json"
            if path.exists():
                return
            status("evaluation", after=n)
            seeds = (
                cfg["evaluation"]["final_seeds"]
                if final
                else cfg["evaluation"]["seeds"]
            )
            result = evaluate(
                env, agent, seeds, root / "evaluation_trajectories" / f"{n:04d}"
            )
            save_json(
                path, dict(result, after_training_episodes=n, fingerprint=fingerprint)
            )

        try:
            status("ready", resumed=saved["episode"] > 0)
            for episode in range(saved["episode"], cfg["episodes"]):
                if episode in cfg["evaluation"]["after_episodes"]:
                    evaluation(episode)
                trajectory, summary = training_trajectory(
                    root, env, agent, cfg, fingerprint, episode, status
                )
                update = agent.end_episode(
                    trajectory, episode, flush=(episode + 1) % 4 == 0
                )
                record = dict(summary, episode=episode + 1, update=update)
                saved = dict(
                    episode=episode + 1,
                    agent=snapshot(),
                    rng=rng_state(),
                    history=saved["history"] + [record],
                    elapsed=base + time.monotonic() - start,
                )
                store.save(saved)
                (root / "pending.pkl").unlink(missing_ok=True)
                save_json(root / "episodes.json", saved["history"])
                status(
                    "episode_committed",
                    last_episode=record,
                    decisions=sum(x["decisions"] for x in saved["history"]),
                )
            evaluation(cfg["episodes"], final=True)
            save_json(
                root / "DONE.json",
                dict(
                    fingerprint=fingerprint,
                    episodes=saved["episode"],
                    final_evaluation_episodes=len(cfg["evaluation"]["final_seeds"]),
                ),
            )
            status("complete")
        finally:
            env.close()
