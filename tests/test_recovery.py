from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from vimc.algorithms.context import ContextAgent
from vimc.config import read_config
from vimc.identity import ROOT, package_hashes, portable
from vimc.runner import EpisodeCheckpoints
from vimc.storage import Checkpoints, read_pending, save_pending, save_pickle


class MeanPredictor:
    def __init__(self, kind, cfg):
        self.fits = 0

    def fit(self, x, y):
        self.fits += 1


class RecoveryTests(unittest.TestCase):
    def test_portable_identity(self):
        self.assertEqual(
            portable({"expert": {"manifest": str(ROOT / "assets/data")}}),
            {"expert": {"manifest": "assets/data"}},
        )
        self.assertIn("algorithms/context.py", package_hashes())

    def test_pending_corruption(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "pending.pkl"
            save_pending(path, {"episode": 14})
            self.assertEqual(read_pending(path), {"episode": 14})
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_pending(path)

    @patch("vimc.runner.restore_rng")
    def test_restore_across_snapshot_boundary(self, restore_rng):
        for method in ("VIMC", "VIMC-Pro"):
            with self.subTest(method=method), TemporaryDirectory() as directory:
                root = Path(directory)
                cfg = read_config(ROOT / "configs/maze.json", method, 0)
                store = Checkpoints(root, "test")
                agent = ContextAgent(cfg, MeanPredictor)
                writer = EpisodeCheckpoints(store, agent, cfg)
                writer.save({"episode": 0})
                for episode in range(19):
                    observation = np.full((1, 385), episode + 1, np.float32)
                    rows = dict(
                        s=observation,
                        next_s=observation,
                        a=np.array([0]),
                        r=np.array([1.0]),
                        terminated=np.array([True]),
                        truncated=np.array([False]),
                        prediction_version=np.array([episode]),
                        predicted_mc=np.array([1.0 if episode else np.nan]),
                        decision_clock=np.array([2]),
                        decision_total=np.array([2]),
                    )
                    digest = save_pickle(
                        root / "trajectories" / f"{episode:06d}.pkl",
                        dict(trajectory=rows),
                    )
                    agent.rng.random()
                    pending = dict(
                        trajectory_sha256=digest,
                        exploration_rng=agent.rng.bit_generator.state,
                        rng={},
                    )
                    agent.end_episode(rows, episode)
                    writer.save({"episode": episode + 1}, pending)
                restored = ContextAgent(cfg, MeanPredictor)
                EpisodeCheckpoints(store, restored, cfg).restore(store.load())
                np.testing.assert_array_equal(restored.x, agent.x)
                np.testing.assert_array_equal(restored.y, agent.y)
                self.assertEqual(
                    restored.rng.bit_generator.state, agent.rng.bit_generator.state
                )
                self.assertEqual(restored.updates, agent.updates)
                self.assertNotIn("next_s", restored.context)
                if restored.groups is not None:
                    self.assertEqual(
                        list(restored.groups.fifo), list(agent.groups.fifo)
                    )
