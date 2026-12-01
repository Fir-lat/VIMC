from pathlib import Path
import uuid
import numpy as np
from .policy_core import ActionHistory, FrozenDino
from .rewards import RewardTracker, reward_spec
from .sim_process import SimulatorProcess


class DonkeyEnv:
    def __init__(self, cfg, simulator, native, vision, work, lane=0, device="cuda"):
        from .environment_contract import verify_config

        verify_config(cfg)
        self.cfg = cfg
        self.simulator = simulator
        self.native = native
        self.work = Path(work)
        self.lane = lane
        self.dino = FrozenDino(str(vision), device=device)
        self.proc = None
        self.reuse_player = cfg.get("profile") == "smoke"

    def reset(self, seed, episode=None):
        if self.proc is None:
            self.proc = SimulatorProcess(
                self.simulator,
                self.native,
                self.work / uuid.uuid4().hex,
                self.lane,
                renderer="llvmpipe",
            )
            self.client = self.proc.start()
        rng = np.random.default_rng(seed)
        self.raw, reset = self.client.reset(
            seed if episode is None else episode,
            seed,
            float(rng.uniform(-0.1, 0.1)),
            float(rng.uniform(-5, 5)),
        )
        self.track = self.client.track()
        self.reset_info = {k: v for k, v in reset.items() if k != "image"}
        self.tracker = RewardTracker(
            reward_spec(self.cfg["reward_family"]), self.track, reset
        )
        self.history = ActionHistory()
        self.steps = 0
        self.progress = 0.0
        self.stall = 0
        self.stall_events = 0
        return self.history.state(self.dino.encode([self.raw])[0])

    def step(self, action):
        raw, info = self.client.step(action)
        self.steps += 1
        if info["action"] != action:
            raise RuntimeError("Executed action mismatch")
        if info["progress"] + 1e-12 < self.progress:
            raise RuntimeError("Progress went backwards")
        if (
            abs(info["progress_reward"] - 100 * (info["progress"] - self.progress))
            > 1e-6
        ):
            raise RuntimeError("Progress audit failed")
        if self.steps == self.cfg.get("smoke_steps") and not info["terminated"]:
            info = dict(info, truncated=True, termination_reason="time_limit")
        fields = self.tracker.step(info)
        self.history.append_executed(action)
        state = self.history.state(self.dino.encode([raw])[0])
        self.stall = 0 if info["progress"] > self.progress + 1e-10 else self.stall + 1
        if self.stall == 50:
            self.stall_events += 1
        self.progress = info["progress"]
        self.raw = raw
        if (info["terminated"] or info["truncated"]) and info[
            "termination_reason"
        ] not in ("success", "collision", "out_of_track", "time_limit"):
            raise RuntimeError("Infrastructure failure is not an episode end")
        if self.steps > 1000 or (
            self.steps == 1000 and not (info["terminated"] or info["truncated"])
        ):
            raise RuntimeError("Wrong horizon")
        return (
            state,
            float(fields["reward"]),
            bool(info["terminated"]),
            bool(info["truncated"]),
            dict(info=info, components=fields),
        )

    def close(self):
        if self.proc is not None:
            self.proc.close()
            self.proc = None
