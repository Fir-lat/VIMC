import math
import json
from pathlib import Path

import numpy as np

ROAD = json.loads((Path(__file__).parent / "road-definition.json").read_text())

ARMS = ("donkey", "torcs", "carracing", "deepracer", "metadrive")
COMPONENTS = (
    "reward_motion",
    "reward_speed",
    "reward_center",
    "reward_time",
    "reward_terminal",
)


def reward_spec(name):
    if name not in ARMS:
        raise ValueError("Unknown reward family")
    return dict(
        name=name,
        version=2,
        cte_limit_native=ROAD["cte_limit_native"],
        track_width_native=ROAD["track_width_native"],
        speed_reference_native=80.0 / 3.6,
        mc_target="discounted_return",
        time_limit="finite_horizon_zero_tail",
        decision_seconds=0.1,
    )


class TrackProjection:
    def __init__(self, geometry, reset):
        if geometry.get("coordinate_system") != "native_unity":
            raise ValueError("Track coordinates must be native Unity coordinates")
        nodes = geometry["nodes"]
        self.points = np.asarray([[n["x"], n["z"]] for n in nodes], dtype=np.float64)
        self.cumulative = np.asarray(
            [n["cumulative_distance"] for n in nodes], dtype=np.float64
        )
        self.length = float(geometry["length"])
        self.vectors = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        if (
            len(nodes) < 4
            or not np.isfinite(self.points).all()
            or not np.isfinite(self.cumulative).all()
            or np.any(self.lengths <= 0)
            or not np.allclose(self.points[0], self.points[-1], atol=1e-5, rtol=0)
        ):
            raise ValueError("Invalid closed centerline")
        np.testing.assert_allclose(
            np.diff(self.cumulative), self.lengths, atol=2e-4, rtol=2e-5
        )
        if (
            abs(self.cumulative[0]) > 1e-8
            or abs(self.cumulative[-1] - self.length) > 1e-5
        ):
            raise ValueError("Invalid track length")
        self.segment = 0
        self.arc, self.cte = self.project(reset["position_native"], global_search=True)
        self.check_cte(reset)

    def project(self, position, global_search=False):
        position = np.asarray(position, dtype=np.float64)[[0, 2]]
        if not np.isfinite(position).all():
            raise ValueError("Nonfinite position")
        n = len(self.vectors)
        ids = np.arange(n) if global_search else (self.segment + np.arange(-3, 4)) % n
        vectors = self.vectors[ids]
        frac = np.clip(
            np.sum((position - self.points[ids]) * vectors, axis=1)
            / self.lengths[ids] ** 2,
            0,
            1,
        )
        offset = position - (self.points[ids] + frac[:, None] * vectors)
        best = int(np.argmin(np.sum(offset**2, axis=1)))
        self.segment = int(ids[best])
        dx, dz = vectors[best]
        ox, oz = offset[best]
        sign = -1 if dz * ox - dx * oz < 0 else 1
        return (
            float(
                self.cumulative[self.segment] + frac[best] * self.lengths[self.segment]
            ),
            float(sign * np.linalg.norm(offset[best])),
        )

    def check_cte(self, sample):
        if abs(self.cte - float(sample["cte_native"])) > 2e-3:
            raise ValueError(
                "Reward centerline projection disagrees with simulator CTE"
            )

    def advance(self, samples):
        distance = 0.0
        for sample in samples:
            arc, self.cte = self.project(sample["position_native"])
            delta = arc - self.arc
            if delta > self.length / 2:
                delta -= self.length
            elif delta < -self.length / 2:
                delta += self.length
            distance += delta
            self.arc = arc
            self.check_cte(sample)
        return distance, self.vectors[self.segment] / self.lengths[self.segment]


class RewardTracker:
    def __init__(self, spec, geometry, reset):
        if spec != reward_spec(spec["name"]):
            raise ValueError("Unsupported reward specification")
        self.spec = spec
        self.track = TrackProjection(geometry, reset)
        self.max_progress = float(reset["progress"])
        self.tick = int(reset["physics_tick"])

    def step(self, info):
        n = int(info["executed_substeps"])
        if n not in range(1, 6) or len(info["substeps"]) != n:
            raise ValueError("Invalid substep count")
        if [s["physics_tick"] for s in info["substeps"]] != list(
            range(self.tick + 1, self.tick + n + 1)
        ):
            raise ValueError("Noncontiguous reward telemetry")
        if info["physics_tick"] != self.tick + n:
            raise ValueError("Wrong final physics tick")
        if abs(info["simulated_seconds"] - n * 0.02) > 1e-7:
            raise ValueError("Invalid reward duration")
        distance, tangent = self.track.advance(info["substeps"])
        self.tick += n
        self.track.check_cte(info)
        velocity = np.asarray(info["velocity_native"], dtype=np.float64)
        angles = np.deg2rad(np.asarray(info["rotation_euler"], dtype=np.float64))
        if (
            velocity.shape != (3,)
            or angles.shape != (3,)
            or not np.isfinite(np.r_[velocity, angles]).all()
        ):
            raise ValueError("Invalid motion telemetry")
        pitch, yaw, _ = angles
        forward = np.array(
            [
                math.sin(yaw) * math.cos(pitch),
                -math.sin(pitch),
                math.cos(yaw) * math.cos(pitch),
            ]
        )
        body_speed = float(velocity @ forward)
        track_speed = float(velocity[[0, 2]] @ tangent)
        speed = float(np.linalg.norm(velocity[[0, 2]]))
        progress = float(info["progress"])
        if not 0 <= self.max_progress <= progress + 1e-12 <= 1 + 1e-12:
            raise ValueError("Invalid credited progress")
        delta_progress = max(0.0, progress - self.max_progress)
        self.max_progress = progress
        failure = bool(info["out_of_track"] or info["collision"] != "none")
        success = bool(info["success"])
        if success and failure:
            raise ValueError("Success and failure overlap")
        cte = abs(float(info["cte_native"]))
        center = float(np.clip(1 - cte / self.spec["cte_limit_native"], 0, 1))
        out = dict.fromkeys(COMPONENTS, 0.0)
        name = self.spec["name"]
        if name == "donkey":
            out["reward_motion"] = body_speed * center if body_speed > 0 else body_speed
            if failure:
                out["reward_motion"] = 0.0
                out["reward_terminal"] = -1.0
        elif name == "torcs":
            out["reward_motion"] = track_speed
            if failure:
                out["reward_motion"] = 0.0
                out["reward_terminal"] = -1.0
        elif name == "carracing":
            out["reward_motion"] = 1000.0 * delta_progress
            out["reward_time"] = -0.1
            if failure:
                out["reward_motion"] = out["reward_time"] = 0.0
                out["reward_terminal"] = -100.0
        elif name == "deepracer":
            w = self.spec["track_width_native"]
            out["reward_center"] = (
                1.0
                if cte <= 0.1 * w
                else 0.5
                if cte <= 0.25 * w
                else 0.1
                if cte <= 0.5 * w
                else 0.001
            )
            if failure:
                out["reward_center"] = 0.001
        elif name == "metadrive":
            out["reward_motion"] = distance
            out["reward_speed"] = 0.1 * speed / self.spec["speed_reference_native"]
            if failure or success:
                out["reward_motion"] = out["reward_speed"] = 0.0
                out["reward_terminal"] = -5.0 if failure else 10.0
        else:
            raise ValueError(name)
        reward = float(sum(out.values()))
        if not np.isfinite(reward):
            raise ValueError("Nonfinite reward")
        out.update(
            reward=reward,
            signed_track_distance=distance,
            body_forward_speed=body_speed,
            along_track_speed=track_speed,
            planar_speed=speed,
            cte_native=float(info["cte_native"]),
        )
        return out


def validate_reward_trace(data, meta, audits, spec):
    if len(audits) != len(data["r"]):
        raise ValueError("Missing reward audit frames")
    tracker = RewardTracker(spec, meta["reward_track"], meta["reset"])
    recomputed = [tracker.step(info) for info in audits]
    for key in COMPONENTS:
        np.testing.assert_allclose(
            data[key], [r[key] for r in recomputed], atol=1e-9, rtol=1e-9
        )
    np.testing.assert_allclose(
        data["r"], [r["reward"] for r in recomputed], atol=1e-9, rtol=1e-9
    )
    np.testing.assert_allclose(
        data["raw_r"], [x["reward"] for x in audits], atol=1e-9, rtol=1e-9
    )
