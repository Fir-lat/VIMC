from .policy_core import STATE_DIM
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from .mc_core import returns_to_go
from .rewards import COMPONENTS, validate_reward_trace
from .environment_contract import verify_config, verify_trace


from ..identity import sha256 as digest


from ..storage import atomic_writer, save_json


def atomic(path, writer):
    with atomic_writer(path) as stream:
        writer(stream)


def save_npz(path, values):
    atomic(path, lambda f: np.savez_compressed(f, **values))


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class Store:
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        verify_config(identity["config"])
        self.identity = identity
        self.identity_hash = fingerprint(identity)
        file = self.root / "identity.json"
        if file.exists():
            previous = json.loads(file.read_text())
            if previous != identity:
                raise RuntimeError("Source/config/assets fingerprint changed")
        else:
            save_json(file, identity)

    def episode_dir(self, phase, episode):
        return self.root / "trajectories" / phase / f"episode-{episode:06d}"

    def load_episode(self, phase, episode, version):
        folder = self.episode_dir(phase, episode)
        marker = folder / "COMPLETE.json"
        if not marker.exists():
            return None
        meta = json.loads(marker.read_text())
        if (
            meta["identity_hash"] != self.identity_hash
            or meta["context_version"] != version
            or meta["episode_id"] != episode
        ):
            raise RuntimeError(
                "Pending trajectory belongs to another policy/configuration"
            )
        for name, expected in meta["files"].items():
            if digest(folder / name) != expected:
                raise RuntimeError(
                    "Trajectory checksum mismatch: " + str(folder / name)
                )
        with np.load(folder / "trajectory.npz", allow_pickle=False) as archive:
            data = {k: archive[k] for k in archive.files}
        self.validate(data)
        verify_trace(meta, json.loads((folder / "physics-audit.json").read_text()))
        spec = self.identity.get("config", {}).get("reward")
        if spec is not None:
            validate_reward_trace(
                data,
                meta,
                json.loads((folder / "physics-audit.json").read_text()),
                spec,
            )
        return data, meta

    def validate(self, data):
        n = len(data["r"])
        if (
            not 0 < n <= 1000
            or data["s"].shape != (n, STATE_DIM)
            or data["next_s"].shape != (n, STATE_DIM)
        ):
            raise ValueError("Trajectory dimensions/horizon are invalid")
        if not np.isfinite(data["s"]).all() or not np.isfinite(data["r"]).all():
            raise ValueError("Nonfinite trajectory")
        ends = np.logical_or(data["terminated"], data["truncated"])
        if not ends[-1] or ends[:-1].any():
            raise ValueError("Only complete episodes may be staged")
        cfg = self.identity.get("config", {})
        spec = cfg.get("reward")
        raw_reward = data["raw_r"] if spec is not None else data["r"]
        np.testing.assert_allclose(
            data["progress_reward"] + data["failure_penalty"] + data["step_penalty"],
            raw_reward,
            rtol=0,
            atol=1e-7,
        )
        np.testing.assert_array_equal(data["step_penalty"], np.full(n, -0.05))
        if spec is not None:
            np.testing.assert_allclose(
                sum(data[k] for k in COMPONENTS), data["r"], rtol=0, atol=1e-9
            )
            np.testing.assert_array_equal(data["shaped_r"], data["r"])
        np.testing.assert_array_equal(
            data["return_to_go"], returns_to_go(data["r"], cfg.get("gamma", 0.99))
        )
        if np.any(data["a"] < 0) or np.any(data["a"] > 8):
            raise ValueError("Invalid action ID")
        if np.any(data["executed_substeps"] < 1) or np.any(
            data["executed_substeps"] > 5
        ):
            raise ValueError("Invalid physics count")
        if np.any(data["executed_substeps"][~data["terminated"]] != 5):
            raise ValueError("Nonterminal action did not execute five substeps")

    def stage_episode(self, phase, episode, data, meta, frames, audits):
        self.validate(data)
        verify_trace(meta, audits)
        spec = self.identity.get("config", {}).get("reward")
        if spec is not None:
            validate_reward_trace(data, meta, audits, spec)
        folder = self.episode_dir(phase, episode)
        if (folder / "COMPLETE.json").exists():
            raise RuntimeError("Refusing to overwrite a completed trajectory")
        folder.mkdir(parents=True, exist_ok=True)
        save_npz(folder / "trajectory.npz", data)

        def copy_frames(output):
            with Path(frames).open("rb") as source:
                shutil.copyfileobj(source, output)

        atomic(folder / "frames.tar", copy_frames)
        save_json(folder / "physics-audit.json", audits)
        record = {
            **meta,
            "identity_hash": self.identity_hash,
            "episode_id": episode,
            "phase": phase,
            "files": {
                name: digest(folder / name)
                for name in ["trajectory.npz", "frames.tar", "physics-audit.json"]
            },
        }
        save_json(folder / "COMPLETE.json", record)
        return record
