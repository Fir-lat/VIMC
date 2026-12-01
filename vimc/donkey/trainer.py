from ..algorithms.group_per import STRATEGY
from ..algorithms.query_plan import lane_predictions
from pathlib import Path
from dataclasses import dataclass
from functools import partial
import copy
from concurrent.futures import ThreadPoolExecutor
import fcntl
from io import BytesIO
import json
import tarfile
import time
import uuid
import numpy as np
from .mc_core import MCRegressor, returns_to_go
from .policy_core import (
    N_ACTIONS,
    STATE_DIM,
    ActionHistory,
    FrozenDino,
    action_queries,
    exploration_rng,
    epsilon_online_episode,
    select_action_episode,
)
from contextlib import ExitStack
from .sync_client import InfrastructureError
from .sim_process import SimulatorProcess
from .rewards import RewardTracker, reward_spec
from .environment_contract import verify_config, training_identity
from .warm_start import initialize_context
from .pinned_group import PinnedContext, PinnedStore, PinnedFifoContext
from .storage import digest, save_json, save_npz

NORMAL_ENDS = {"success", "collision", "out_of_track", "time_limit"}


@dataclass
class Lane:
    episode: int
    seed: int
    reward_track: dict
    reward_tracker: RewardTracker
    history: ActionHistory
    raw: bytes
    reset: dict
    rows: list
    audits: list
    directory: Path
    tar: tarfile.TarFile
    started: float
    stall: int
    stall_events: int
    max_progress: float
    state: np.ndarray | None = None


class Campaign:
    """Collect synchronized lanes against a frozen policy, then commit one shared fit."""

    def __init__(self, args):
        self.args = args
        self.cfg = args.config
        cfg = self.cfg
        verify_config(cfg)
        if (
            cfg["admission_rule"] != "all"
            or cfg["strategy"] not in (STRATEGY, "pinned_fifo")
            or cfg["arm"] != "donkey"
        ):
            raise ValueError("Context method is inconsistent")
        if not 1 <= cfg["n_lanes"] <= 4:
            raise ValueError("The vision encoder supports one to four lanes")
        if cfg["max_steps"] != cfg["environment"]["max_steps"] or cfg["gamma"] != 0.99:
            raise ValueError("Scientific configuration changed")
        if cfg["reward"] != reward_spec(cfg["arm"]):
            raise ValueError("Reward configuration changed")
        if cfg["total_training_episodes"] % cfg["n_lanes"]:
            raise ValueError("Training budget must contain full rounds")
        args.output.mkdir(parents=True, exist_ok=True)
        self.lock = (args.output / "campaign.lock").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock.close()
            raise RuntimeError(
                f"Another process owns campaign {args.output}"
            ) from error
        identity = training_identity(cfg, args.simulator_sha256)
        self.store = PinnedStore(args.output, identity)
        self.started = time.monotonic()
        self.base_elapsed = 0.0
        self.rngs = [exploration_rng(i, cfg["seed"]) for i in range(cfg["n_lanes"])]
        self.context = None
        self.state = dict(
            next_episode=0,
            context_version=0,
            archive_next_id=0,
            rng_states=[copy.deepcopy(r.bit_generator.state) for r in self.rngs],
            training_records=[],
            evaluation_blocks=[],
            elapsed_seconds=0.0,
            created_at=time.time(),
        )
        self.probe_states = np.empty((0, STATE_DIM), np.float32)
        self.probe_q = np.empty((0, N_ACTIONS), np.float64)
        restored = self.store.restore(cfg)
        if restored:
            self.context, self.state, self.probe_states, self.probe_q = restored
            self.base_elapsed = self.state["elapsed_seconds"]
            for rng, state in zip(self.rngs, self.state["rng_states"]):
                rng.bit_generator.state = state
        if restored is None and cfg.get("warm_start"):
            expert, receipt = initialize_context(dict(cfg, strategy="fifo"))
            self.context = (
                PinnedContext if cfg["strategy"] == STRATEGY else PinnedFifoContext
            )(cfg, expert)
            self.state.update(
                context_version=1, archive_next_id=len(self.context), warm_start=receipt
            )
        model = MCRegressor(
            dict(
                method="tabpfn35",
                model_path=str(args.model_path),
                n_estimators=cfg["tabpfn"]["n_estimators"],
                device=cfg["device"],
                seed=cfg["seed"],
                fast_numeric_preprocessing=cfg["fast_numeric_preprocessing"],
            )
        )
        self.model = model
        self.dino = FrozenDino(str(args.vision_path), device=cfg["device"])
        self.pool = ThreadPoolExecutor(max_workers=cfg["n_lanes"])
        if len(self.context):
            self.fit_model(self.context, restore=restored is not None)
        if restored is None:
            self.checkpoint()
        self.event(
            "ready",
            resumed=restored is not None,
            context_rows=len(self.context),
            warm_start=self.state.get("warm_start"),
        )

    def event(self, event, **fields):
        row = dict(
            event=event,
            arm=self.cfg["arm"],
            time=time.time(),
            context_version=self.state["context_version"],
            next_episode=self.state["next_episode"],
            **fields,
        )
        with (self.args.output / "events.jsonl").open("a") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
        save_json(self.args.output / "progress.json", row)
        print(json.dumps(row, allow_nan=False), flush=True)

    def checkpoint(self):
        self.state["elapsed_seconds"] = (
            self.base_elapsed + time.monotonic() - self.started
        )
        self.state["rng_states"] = [
            copy.deepcopy(r.bit_generator.state) for r in self.rngs
        ]
        self.store.save_checkpoint(
            self.context, self.state, self.probe_states, self.probe_q
        )

    def fit_model(self, context, restore=False):
        context = context.fit_view()
        self.event("fit_start", context_rows=len(context))
        self.model.fit_context(context)
        states = (
            self.probe_states
            if restore
            else context.data["s"][
                np.unique(np.linspace(0, len(context) - 1, 4, dtype=int))
            ]
        )
        queries = np.concatenate([action_queries(s) for s in states])
        predictions = self.model.predict(queries).reshape(len(states), N_ACTIONS)
        if not np.isfinite(predictions).all():
            raise RuntimeError("Nonfinite model probe predictions")
        if restore:
            np.testing.assert_allclose(predictions, self.probe_q, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(predictions.argmax(1), self.probe_q.argmax(1))
        self.probe_states = states.copy()
        self.probe_q = predictions.copy()
        self.event(
            "model_ready",
            greedy_actions=self.probe_q.argmax(1).tolist(),
            context_rows=len(context),
        )

    def parallel(self, function, items):
        futures = [self.pool.submit(function, item) for item in items]
        results = {}
        errors = []
        for future in futures:
            try:
                key, value = future.result()
                results[key] = value
            except Exception as error:
                errors.append(error)
        errors.sort(key=lambda error: isinstance(error, InfrastructureError))
        return results, errors

    def collect(self, assignments, phase, evaluation=False):
        version = self.state["context_version"]
        done = {}
        pending = []
        for lane, episode, seed in assignments:
            saved = self.store.load_episode(phase, episode, version)
            if saved is not None:
                done[episode] = saved
                if not evaluation:
                    self.rngs[lane].bit_generator.state = saved[1]["rng_after"]
            else:
                pending.append((lane, episode, seed))
        original_rng = {
            lane: copy.deepcopy(self.rngs[lane].bit_generator.state)
            for lane, _, _ in pending
        }
        for attempt in range(1, 4):
            if not pending:
                return [done[e] for _, e, _ in assignments]
            envs = {}
            actors = {}
            try:
                for lane, _, _ in pending:
                    if not evaluation:
                        self.rngs[lane].bit_generator.state = copy.deepcopy(
                            original_rng[lane]
                        )

                created, errors = self.parallel(
                    partial(self.start_lane, phase=phase, envs=envs), pending
                )
                actors.update(created)
                if errors:
                    raise errors[0]
                self.rollout(actors, envs, done, phase, evaluation, version)
                pending = []
            except InfrastructureError as error:
                self.event(
                    "infrastructure_retry",
                    phase=phase,
                    attempt=attempt,
                    error=repr(error),
                    complete_episodes=sorted(done),
                )
                pending = [item for item in pending if item[1] not in done]
                if attempt == 3:
                    raise
            finally:
                with ExitStack() as cleanup:
                    for process in envs.values():
                        cleanup.callback(process.close)
                    for actor in actors.values():
                        cleanup.callback(actor.tar.close)
        return [done[e] for _, e, _ in assignments]

    def start_lane(self, item, phase, envs):
        lane, episode, seed = item
        directory = self.args.local_work / f"{phase}-{episode}-{uuid.uuid4().hex}"
        process = SimulatorProcess(
            self.args.simulator,
            self.args.native,
            directory,
            lane,
            test_mode=False,
            renderer=self.args.renderer,
        )
        envs[lane] = process
        client = process.start()
        init = np.random.default_rng(seed)
        lateral = float(init.uniform(-0.1, 0.1))
        yaw = float(init.uniform(-5, 5))
        raw, reset = client.reset(episode, seed, lateral, yaw)
        geometry = client.track()
        reward_tracker = RewardTracker(self.cfg["reward"], geometry, reset)
        return lane, Lane(
            episode=episode,
            seed=seed,
            reward_track=geometry,
            reward_tracker=reward_tracker,
            history=ActionHistory(),
            raw=raw,
            reset=reset,
            rows=[],
            audits=[],
            directory=directory,
            tar=tarfile.open(directory / "frames.tar", "w"),
            started=time.monotonic(),
            stall=0,
            stall_events=0,
            max_progress=0.0,
        )

    def record_step(
        self, lane, actor, raw, info, visual, action, explore, values, version, phase
    ):
        t = len(actor.rows)
        if t + 1 == self.cfg.get("smoke_steps") and not info["terminated"]:
            info = dict(info, truncated=True, termination_reason="time_limit")
        if info["action"] != action:
            raise RuntimeError("Simulator executed another action")
        if info["progress"] + 1e-12 < actor.max_progress:
            raise RuntimeError("Progress moved backwards")
        if (
            abs(info["progress_reward"] - 100 * (info["progress"] - actor.max_progress))
            > 1e-6
        ):
            raise RuntimeError("Progress reward audit failed")
        failure = info["collision"] != "none" or info["out_of_track"]
        if info["failure_penalty"] != (-100 if failure else 0):
            raise RuntimeError("Failure penalty audit failed")
        reward_fields = actor.reward_tracker.step(info)
        image = tarfile.TarInfo(f"{t:04d}.jpg")
        image.size = len(actor.raw)
        actor.tar.addfile(image, BytesIO(actor.raw))
        actor.history.append_executed(action)
        next_state = actor.history.state(visual)
        actor.rows.append(
            dict(
                s=actor.state,
                next_s=next_state,
                a=action,
                r=reward_fields["reward"],
                raw_r=info["reward"],
                shaped_r=reward_fields["reward"],
                terminated=info["terminated"],
                truncated=info["truncated"],
                step=t,
                random_action=explore,
                predictions=np.asarray(values),
                predicted_mc=float(values[action]),
                prediction_version=version,
                progress_reward=info["progress_reward"],
                failure_penalty=info["failure_penalty"],
                step_penalty=info["step_penalty"],
                progress=info["progress"],
                executed_substeps=info["executed_substeps"],
                simulated_seconds=info["simulated_seconds"],
                request_id=info["request_id"],
                physics_tick=info["physics_tick"],
            )
        )
        actor.rows[-1].update({k: v for k, v in reward_fields.items() if k != "reward"})
        actor.audits.append({k: v for k, v in info.items() if k != "image"})
        actor.state = next_state
        actor.raw = raw
        actor.stall = (
            0 if info["progress"] > actor.max_progress + 1e-10 else actor.stall + 1
        )
        if actor.stall == 50:
            actor.stall_events += 1
        actor.max_progress = info["progress"]
        if (t + 1) % 25 == 0:
            self.event(
                "sampling",
                phase=phase,
                lane=lane,
                episode=actor.episode,
                steps=t + 1,
                progress=info["progress"],
            )
        return info

    def finish_lane(self, lane, actor, info, phase, evaluation, version):
        if info["termination_reason"] not in NORMAL_ENDS:
            raise RuntimeError("Infrastructure error was treated as an episode ending")
        image = tarfile.TarInfo(f"{len(actor.rows):04d}.jpg")
        image.size = len(actor.raw)
        actor.tar.addfile(image, BytesIO(actor.raw))
        actor.tar.close()
        rows = {
            key: np.asarray([row[key] for row in actor.rows]) for key in actor.rows[0]
        }
        rows["return_to_go"] = returns_to_go(rows["r"], self.cfg["gamma"])
        meta = dict(
            lane=lane,
            reset_seed=actor.seed,
            context_version=version,
            reset={k: v for k, v in actor.reset.items() if k != "image"},
            reward_track=actor.reward_track,
            reward_family=self.cfg["arm"],
            mc_target="discounted_return",
            gamma=self.cfg["gamma"],
            discounted_return=float(rows["return_to_go"][0]),
            original_return=float(rows["raw_r"].sum()),
            steps=len(rows["r"]),
            reward=float(rows["r"].sum()),
            max_progress=float(info["progress"]),
            success=bool(info["success"]),
            collision=info["collision"] != "none",
            out_of_track=bool(info["out_of_track"]),
            truncated=bool(info["truncated"]),
            termination_reason=info["termination_reason"],
            stall_events=actor.stall_events,
            simulated_seconds=float(rows["simulated_seconds"].sum()),
            wall_seconds=time.monotonic() - actor.started,
            epsilon=0.0 if evaluation else epsilon_online_episode(actor.episode),
            rng_after=None
            if evaluation
            else copy.deepcopy(self.rngs[lane].bit_generator.state),
            frames_bytes=(actor.directory / "frames.tar").stat().st_size,
        )
        meta = self.store.stage_episode(
            phase,
            actor.episode,
            rows,
            meta,
            actor.directory / "frames.tar",
            actor.audits,
        )
        (actor.directory / "frames.tar").unlink()
        self.event(
            "episode_staged",
            phase=phase,
            episode=actor.episode,
            lane=lane,
            steps=meta["steps"],
            reward=meta["reward"],
        )
        return rows, meta

    def rollout(self, actors, envs, done, phase, evaluation, version):
        active = sorted(actors)
        visuals = self.dino.encode([actors[lane].raw for lane in active])
        for lane, visual in zip(active, visuals):
            actors[lane].state = actors[lane].history.state(visual)
        while active:
            queries = np.stack([action_queries(actors[lane].state) for lane in active])
            batch = (
                lane_predictions(
                    self.model.predict,
                    queries,
                    constant=self.model.constant is not None,
                )
                if len(self.context)
                else np.full((len(active), N_ACTIONS), np.nan)
            )
            values = dict(zip(active, batch))
            if len(self.context) and not all(
                np.isfinite(v).all() for v in values.values()
            ):
                raise RuntimeError("Nonfinite action values")
            if any(len(actors[lane].rows) >= self.cfg["max_steps"] for lane in active):
                raise RuntimeError("Simulator exceeded the episode horizon")
            actions = {}
            for lane in active:
                actions[lane] = (
                    (int(np.argmax(values[lane])), False)
                    if evaluation
                    else select_action_episode(
                        values[lane], self.rngs[lane], actors[lane].episode
                    )
                )

            def step(lane):
                return lane, envs[lane].client.step(actions[lane][0])

            responses, step_errors = self.parallel(step, active)
            successful = [lane for lane in active if lane in responses]
            next_visuals = (
                self.dino.encode([responses[lane][0] for lane in successful])
                if successful
                else []
            )
            for lane, visual in zip(successful, next_visuals):
                actor = actors[lane]
                raw, info = responses[lane]
                action, explore = actions[lane]
                info = self.record_step(
                    lane,
                    actor,
                    raw,
                    info,
                    visual,
                    action,
                    explore,
                    values[lane],
                    version,
                    phase,
                )
                if info["terminated"] or info["truncated"]:
                    done[actor.episode] = self.finish_lane(
                        lane, actor, info, phase, evaluation, version
                    )
            if step_errors:
                raise step_errors[0]
            active = [lane for lane in active if actors[lane].episode not in done]

    def train_round(self):
        first = self.state["next_episode"]
        lanes = self.cfg["n_lanes"]
        assignments = [
            (lane, first + lane, cfg_seed)
            for lane, cfg_seed in enumerate(
                self.cfg["reset"]["seeds"][first : first + lanes]
            )
        ]
        trajectories = self.collect(assignments, "train")
        candidate = copy.deepcopy(self.context)
        receipts = []
        archive_next = self.state["archive_next_id"]
        records = []
        for (data, meta), (_, episode, _) in zip(trajectories, assignments):
            receipt = candidate.add(
                episode, data, self.cfg["gamma"], self.state["context_version"]
            )
            receipts.append(receipt)
            if (
                not receipt["accepted"]
                or receipt["threshold"] is not None
                or receipt["clipped"]
            ):
                raise AssertionError("FIFO rejected a complete trajectory")
            count = len(data["r"])
            archive_ids = np.arange(archive_next, archive_next + count, dtype=np.int64)
            archive_next += count
            context_ids = np.full(count, -1, np.int64)
            context_ids[: len(receipt["incoming_row_ids"])] = receipt[
                "incoming_row_ids"
            ]
            folder = self.store.episode_dir("train", episode)
            row_file = folder / "ROW_IDS.npz"
            if row_file.exists():
                with np.load(row_file, allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved["archive_row_id"], archive_ids)
                    np.testing.assert_array_equal(saved["context_row_id"], context_ids)
            else:
                save_npz(
                    row_file,
                    dict(archive_row_id=archive_ids, context_row_id=context_ids),
                )
            records.append(
                dict(
                    episode_id=episode,
                    lane=meta["lane"],
                    reset_seed=meta["reset_seed"],
                    steps=meta["steps"],
                    reward=meta["reward"],
                    original_return=meta["original_return"],
                    discounted_return=meta["discounted_return"],
                    reward_family=meta["reward_family"],
                    success=meta["success"],
                    max_progress=meta["max_progress"],
                    collision=meta["collision"],
                    out_of_track=meta["out_of_track"],
                    stall_events=meta["stall_events"],
                    simulated_seconds=meta["simulated_seconds"],
                    admission=receipt,
                    trajectory_sha256=meta["files"]["trajectory.npz"],
                    row_ids_sha256=digest(row_file),
                )
            )
        changed = any(r["added"] or r["removed"] for r in receipts)
        if changed:
            candidate.select(first + lanes - 1)
            self.fit_model(candidate)
            candidate.commit_selection(first + lanes - 1)
            save_json(
                self.args.output / "group_audits" / f"{first + lanes - 1:04d}.json",
                candidate.audit,
            )
        self.context = candidate
        self.state["next_episode"] = first + lanes
        self.state["archive_next_id"] = archive_next
        if changed:
            self.state["context_version"] += 1
        self.state["training_records"].extend(records)
        self.checkpoint()
        for record in records:
            save_json(
                self.store.episode_dir("train", record["episode_id"])
                / "COMMITTED.json",
                record,
            )
        self.event(
            "round_committed",
            training_episodes=first + lanes,
            context_rows=len(candidate),
            accepted=sum(r["accepted"] for r in receipts),
            evicted_rows=sum(r["removed"] for r in receipts),
            returns=[r["reward"] for r in records],
        )

    def evaluate(self, after):
        if after in self.state["evaluation_blocks"]:
            return
        seeds = (
            self.cfg["evaluation"]["final_seeds"]
            if after == self.cfg["total_training_episodes"]
            else self.cfg["evaluation"]["seeds"]
        )
        phase = f"eval-{after:04d}"
        records = []
        rng_before = [copy.deepcopy(r.bit_generator.state) for r in self.rngs]
        lanes = self.cfg["n_lanes"]
        for first in range(0, len(seeds), lanes):
            assignments = [
                (lane, first + lane, seed)
                for lane, seed in enumerate(seeds[first : first + lanes])
            ]
            records.extend(
                meta for _, meta in self.collect(assignments, phase, evaluation=True)
            )
        assert rng_before == [r.bit_generator.state for r in self.rngs]
        records.sort(key=lambda r: r["episode_id"])
        summary = dict(
            after_training_episodes=after,
            episodes=len(records),
            reset_seeds=seeds,
            context_version=self.state["context_version"],
            success_rate=float(np.mean([r["success"] for r in records])),
            mean_return=float(np.mean([r["reward"] for r in records])),
            mean_max_progress=float(np.mean([r["max_progress"] for r in records])),
            collision_rate=float(np.mean([r["collision"] for r in records])),
            out_of_track_rate=float(np.mean([r["out_of_track"] for r in records])),
            stall_rate=float(np.mean([r["stall_events"] > 0 for r in records])),
            mean_decisions=float(np.mean([r["steps"] for r in records])),
            mean_simulated_seconds=float(
                np.mean([r["simulated_seconds"] for r in records])
            ),
            reward_family=self.cfg["arm"],
            gamma=self.cfg["gamma"],
            mean_original_return=float(
                np.mean([r["original_return"] for r in records])
            ),
            mean_discounted_return=float(
                np.mean([r["discounted_return"] for r in records])
            ),
            records=records,
        )
        save_json(self.args.output / "evaluations" / f"{after:04d}.json", summary)
        self.state["evaluation_blocks"].append(after)
        self.checkpoint()
        self.event(
            "evaluation_complete",
            after_training_episodes=after,
            episodes=len(records),
            success_rate=summary["success_rate"],
            mean_return=summary["mean_return"],
        )

    def run(self):
        checkpoints = set(self.cfg["evaluation"]["after_episodes"]) | {
            self.cfg["total_training_episodes"]
        }
        try:
            while self.state["next_episode"] < self.cfg["total_training_episodes"]:
                if self.state["next_episode"] in checkpoints:
                    self.evaluate(self.state["next_episode"])
                self.train_round()
            self.evaluate(self.cfg["total_training_episodes"])
            self.checkpoint()
            result = dict(
                arm=self.cfg["arm"],
                training_episodes=self.state["next_episode"],
                final_evaluation_episodes=len(self.cfg["evaluation"]["final_seeds"]),
                context_rows=len(self.context),
                context_version=self.state["context_version"],
                identity_hash=self.store.identity_hash,
                active_wall_seconds=self.state["elapsed_seconds"],
                total_wall_seconds=time.time() - self.state["created_at"],
            )
            save_json(self.args.output / "DONE.json", result)
            self.event(
                "complete",
                **{
                    k: v
                    for k, v in result.items()
                    if k not in ["arm", "context_version"]
                },
            )
        finally:
            self.pool.shutdown(wait=True)
            self.lock.close()
