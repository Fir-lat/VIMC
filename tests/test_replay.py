import unittest

import numpy as np

from vimc.algorithms.group_per import CoverageError, ReplayGroups, probabilities, quota
from vimc.algorithms.query_plan import lane_predictions
from vimc.algorithms.knn_td import KNNTDAgent


class ReplayTests(unittest.TestCase):
    def bank(self, overflow="keep"):
        return ReplayGroups(
            dict(
                algorithm="VIMC-Pro",
                budget=4,
                features=2,
                actions=2,
                group_per=dict(fit_capacity=2, overflow_policy=overflow),
                group_adapter=dict(
                    version="1",
                    representation="visual",
                    visual_slice=[0, 2],
                    clock="elapsed",
                ),
            )
        )

    def append(self, bank, states, episode):
        n = len(states)
        bank.append_episode(
            np.asarray(states),
            np.zeros(n, int),
            np.zeros(n, int),
            None,
            np.arange(n),
            episode,
            predicted_mc=np.zeros(n),
            require_coverage=True,
        )

    def test_eviction_and_rollback(self):
        bank = self.bank("stop")
        self.append(bank, [[1, 0]] * 4, 0)
        self.append(bank, [[0, 1]], 1)
        before = list(bank.fifo), bank.coverage(), bank.next_gid
        with self.assertRaises(CoverageError):
            self.append(bank, [[-1, 0]], 2)
        self.assertEqual((list(bank.fifo), bank.coverage(), bank.next_gid), before)
        self.append(bank, [[0, 1]] * 4, 2)
        self.assertEqual((len(bank.fifo), len(bank.groups)), (4, 1))
        self.assertEqual(next(iter(bank.groups.values())).weight, 12)

    def test_quota_and_probabilities(self):
        rng = np.random.default_rng(42)
        for size in range(1, 65):
            bias = rng.normal(size=size)
            bias[::3] = np.nan
            for values in (bias, np.zeros(size), None):
                weights, _ = probabilities(values, size)
                self.assertAlmostEqual(weights.sum(), 1.0)
                self.assertTrue(np.all(weights >= 0))
                for extra in (0, 1, 17, 123):
                    assigned = quota(weights, extra, rng)
                    self.assertEqual(assigned.sum(), size + extra)
                    self.assertTrue(np.all(assigned >= 1))

    def test_batched_actions_recheck_only_ambiguous_lane(self):
        queries = np.arange(6).reshape(2, 3, 1)
        calls = []

        def predict(x):
            calls.append(len(x))
            if len(x) == 6:
                return np.array([1.0, 1.0, 0.0, 1.0, 2.0, 3.0])
            return np.array([1.0, 1.000001, 0.0])

        values = lane_predictions(predict, queries)
        np.testing.assert_array_equal(values.argmax(1), [1, 2])
        self.assertEqual(calls, [6, 3])

    def test_knn_cutoff_ties(self):
        rng = np.random.default_rng(4)
        bank = KNNTDAgent(dict(seed=4, budget=64, features=3, actions=2, knn_k=3))
        bank.states[:] = rng.integers(-1, 2, size=(64, 3))
        bank.size = 64
        distance = np.square(bank.states).sum(1)
        for k in range(1, 65):
            bank.cfg["knn_k"] = k
            ids, weights = bank.neighbors(np.zeros(3))
            np.testing.assert_array_equal(ids, np.argsort(distance, kind="stable")[:k])
            self.assertAlmostEqual(weights.sum(), 1)
