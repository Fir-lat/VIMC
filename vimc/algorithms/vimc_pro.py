"""VIMC-Pro prioritized context curation for Monte Carlo returns."""

from collections import Counter, deque
from copy import copy
from dataclasses import dataclass
import math
from typing import NamedTuple, Optional

import numpy as np

from . import VIMC_PRO

PREDICTION_SOURCE = "action_time"
DEFAULTS = dict(
    overflow_policy="keep",
    fit_capacity=8192,
    max_guaranteed_groups=6144,
    extra_keep_fraction=0.5,
    similarity_mode="hard_time_bin",
    time_bin_width=5,
    cosine_threshold=0.995,
    within_group="uniform_raw",
    selection_seed=0,
    priority_rule="mean_compressed_bias",
    continuous_time_weight=0.5,
)
MODES = ("uniform_raw", "mean_label", "alternate_sides_raw", "nearest_mean_cycle_raw")


def resolve_curation_options(cfg):
    if cfg["algorithm"] != VIMC_PRO:
        raise ValueError("Prioritized context curation requires VIMC-Pro")
    if "context_strategy" in cfg:
        raise ValueError("Configure VIMC-Pro with context_curation options")
    supplied = dict(cfg.get("context_curation", {}))
    if set(supplied) - DEFAULTS.keys():
        raise ValueError(
            f"Unknown context_curation options: {set(supplied) - DEFAULTS.keys()}"
        )
    p = {**DEFAULTS, **supplied}
    if type(p["max_guaranteed_groups"]) is not int or p["max_guaranteed_groups"] < 0:
        raise ValueError(
            "context_curation.max_guaranteed_groups must be a nonnegative integer"
        )
    for key in ("fit_capacity", "time_bin_width", "selection_seed"):
        if type(p[key]) is not int or p[key] < (0 if key == "selection_seed" else 1):
            raise ValueError(f"Invalid context_curation.{key}")
    if type(cfg["budget"]) is not int or not 0 < p["fit_capacity"] <= cfg["budget"]:
        raise ValueError("Expected 0 < fit_capacity <= budget")
    if not 0 <= p["extra_keep_fraction"] <= 1 or not -1 <= p["cosine_threshold"] <= 1:
        raise ValueError("Invalid VIMC-Pro retention fraction or cosine threshold")
    if (
        p["similarity_mode"] not in ("hard_time_bin", "continuous_time_cosine")
        or p["within_group"] not in MODES
    ):
        raise ValueError("Unknown VIMC-Pro selection or similarity mode")
    if p["overflow_policy"] not in ("keep", "stop", "fifo_until_covered"):
        raise ValueError("Unknown VIMC-Pro overflow policy")
    if p["priority_rule"] != "mean_compressed_bias":
        raise ValueError("Unknown VIMC-Pro priority rule")
    a = cfg.get("group_adapter")
    if (
        not a
        or not a.get("version")
        or not a.get("representation")
        or a.get("clock") not in ("remaining", "elapsed")
    ):
        raise ValueError(
            "Declare a comparable representation, adapter version and clock"
        )
    if a.get("prediction_source", PREDICTION_SOURCE) != PREDICTION_SOURCE:
        raise ValueError("VIMC-Pro requires action-time predictions")
    visual_slice = a.get("visual_slice")
    if not isinstance(visual_slice, (list, tuple)) or len(visual_slice) != 2:
        raise ValueError("Declare an adapter visual_slice with start and stop")
    lo, hi = visual_slice
    if not (type(lo) is int and type(hi) is int and 0 <= lo < hi <= cfg["features"]):
        raise ValueError("Invalid adapter visual_slice")
    if p["similarity_mode"] == "continuous_time_cosine" and (
        a["clock"] != "remaining" or not 0 < p["continuous_time_weight"] < 1
    ):
        raise ValueError(
            "Continuous mode requires a remaining clock and 0 < time weight < 1"
        )
    return p


class Contribution(NamedTuple):
    gid: int
    weight: int
    weighted_return: float
    weighted_prediction: Optional[float]


@dataclass
class Group:
    key: tuple
    rep: np.ndarray
    u: float
    n: int = 0
    weight: int = 0
    weighted_sum: float = 0.0
    paired_n: int = 0
    paired_weight: int = 0
    paired_return_sum: float = 0.0
    paired_prediction_sum: float = 0.0
    last_selected_episode: int = -1

    def adjust_pair(self, row, sign):
        if row.weighted_prediction is None:
            return
        self.paired_n += sign
        self.paired_weight += sign * row.weight
        self.paired_return_sum += sign * row.weighted_return
        self.paired_prediction_sum += sign * row.weighted_prediction
        if self.paired_n == 0:
            self.paired_return_sum = self.paired_prediction_sum = 0.0

    def adjust(self, row, sign):
        self.n += sign
        self.weight += sign * row.weight
        self.weighted_sum += sign * row.weighted_return
        self.adjust_pair(row, sign)


class CoverageError(ValueError):
    def __init__(self, coverage, groups):
        counts = dict(Counter(g.key for g in groups))
        super().__init__(
            f"Cannot cover all groups: {coverage}; groups by (action, bin): {counts}"
        )


class _Representatives:
    """Dense, ID-ordered rows for one (action, bin). A deleted row never participates."""

    def __init__(self, candidates, groups, dim):
        size = max(1, len(candidates))
        self.ids = np.empty(size, np.int64)
        self.vectors = np.empty((size, dim), np.float64)
        self.times = np.empty(size, np.float64)
        self.alive = np.empty(size, bool)
        self.used = self.deleted = 0
        for gid in candidates:
            self.add(gid, groups[gid])

    def add(self, gid, group):
        if self.used == len(self.ids):
            size = 2 * self.used
            self.ids.resize(size, refcheck=False)
            self.vectors.resize((size, self.vectors.shape[1]), refcheck=False)
            self.times.resize(size, refcheck=False)
            self.alive.resize(size, refcheck=False)
        i = self.used
        self.ids[i], self.vectors[i], self.times[i], self.alive[i] = (
            gid,
            group.rep,
            group.u,
            True,
        )
        self.used += 1

    def discard(self, gid):
        i = np.searchsorted(self.ids[: self.used], gid)
        self.alive[i] = False
        self.deleted += 1


class _CoverageUndo:
    """Only needed when an incoming episode could exceed K. Never copy the full bank."""

    def __init__(self, replay):
        self.first_new_gid = replay.next_gid
        self.zero_rows = replay.zero_rows
        self.bucket_order = tuple(replay.buckets)
        self.changed = {}
        self.evicted = []
        self.removed_reps = []

    def remember(self, gid, group):
        if gid < self.first_new_gid and gid not in self.changed:
            self.changed[gid] = copy(group)  # immutable representative stays shared

    def undo(self, replay, appended):
        replay.fifo.extendleft(reversed(self.evicted))
        for _ in range(appended):
            replay.fifo.pop()
        for gid in range(self.first_new_gid, replay.next_gid):
            replay.groups.pop(gid, None)
        replay.groups.update(self.changed)
        replay.groups = dict(sorted(replay.groups.items()))
        replay.next_gid = self.first_new_gid
        replay.zero_rows = self.zero_rows
        # Restore fixed candidate order as well as live membership.
        for key, gid in self.removed_reps:
            replay.buckets.setdefault(key, {})[gid] = None
        replay.buckets = {
            key: dict.fromkeys(
                sorted(
                    gid
                    for gid in replay.buckets.get(key, {})
                    if gid < self.first_new_gid
                )
            )
            for key in self.bucket_order
        }
        replay._clear_indexes()


class ReplayGroups:
    """VIMC-Pro replay bank. Each group stores a visual unit vector v and normalized
    decision time u. Episode weights W accumulate returns and paired predictions
    to estimate the mean prediction error used for sampling probabilities p.
    """

    def __init__(self, cfg):
        self.params = resolve_curation_options(cfg)
        self.capacity = cfg["budget"]
        self.dim = cfg["features"]
        self.actions = cfg["actions"]
        self.lo, self.hi = cfg["group_adapter"]["visual_slice"]
        self.clock = cfg["group_adapter"]["clock"]
        self.next_gid = 0
        self.groups = {}
        self.buckets = {}
        self.fifo = deque()
        self.zero_rows = 0
        self._clear_indexes()

    def _clear_indexes(self):
        self._rep_index = {}
        self._members = None
        self._position = 0

    def __getstate__(self):
        # These lookup tables derive entirely from groups and FIFO. A checkpoint or
        # an independent state_dict() must neither retain nor deep-copy them.
        state = vars(self).copy()
        for key in ("_rep_index", "_members", "_position"):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        vars(self).update(state)
        self._clear_indexes()

    def append_episode(
        self,
        states,
        actions,
        clock,
        total,
        returns,
        episode,
        *,
        predicted_mc,
        require_coverage=False,
    ):
        p = self.params
        states, actions, clock, returns = map(
            np.asarray, (states, actions, clock, returns)
        )
        n = len(states)
        predictions = np.asarray(predicted_mc, np.float64)
        if (
            states.shape != (n, self.dim)
            or actions.shape != (n,)
            or actions.dtype.kind not in "iu"
            or np.any(actions < 0)
            or np.any(actions >= self.actions)
            or clock.shape != (n,)
            or clock.dtype.kind not in "iu"
            or returns.shape != (n,)
            or not isinstance(episode, (int, np.integer))
            or isinstance(episode, bool)
            or episode < 0
            or not np.isfinite(states).all()
            or not np.isfinite(returns).all()
            or predictions.shape != (n,)
            or np.isinf(predictions).any()
        ):
            raise ValueError(
                "Invalid VIMC-Pro trajectory dimensions, actions, clock or finite values"
            )
        if self.clock == "remaining":
            total = np.asarray(total)
            if (
                total.shape != (n,)
                or total.dtype.kind not in "iu"
                or np.any(clock < 1)
                or np.any(clock > total)
            ):
                raise ValueError(
                    "Expected integer pre-decision 1 <= remaining <= total"
                )
        elif np.any(clock < 0):
            raise ValueError("Invalid elapsed clock")
        undo = None
        trim = p["overflow_policy"] == "fifo_until_covered"
        if (
            require_coverage
            and p["overflow_policy"] == "stop"
            and min(self.capacity, len(self.groups) + n) > p["fit_capacity"]
        ):
            undo = _CoverageUndo(self)
        w = int(episode) + 1
        for i in range(n):
            v = states[i, self.lo : self.hi].astype(np.float64)
            scale = np.max(np.abs(v))
            if scale:
                v /= scale
                v /= np.linalg.norm(v)
            t = int(clock[i])
            u = t / int(total[i]) if self.clock == "remaining" else 0.0
            bucket = (
                (t - int(self.clock == "remaining")) // p["time_bin_width"]
                if p["similarity_mode"] == "hard_time_bin"
                else None
            )
            key = (int(actions[i]), bucket)
            candidates = self.buckets.setdefault(key, {})
            gid = self._match(key, candidates, v, u) if scale and candidates else None
            if gid is None:
                gid = self.next_gid
                self.next_gid += 1
                self.groups[gid] = Group(key, v, u)
                if scale:
                    candidates[gid] = None
                    if key in self._rep_index:
                        self._rep_index[key].add(gid, self.groups[gid])
                else:
                    self.zero_rows += 1
                if self._members is not None:
                    self._members[gid] = deque()
            q = float(predictions[i])
            row = Contribution(
                gid, w, w * float(returns[i]), None if math.isnan(q) else w * q
            )
            if undo is not None:
                undo.remember(gid, self.groups[gid])
            self.groups[gid].adjust(row, 1)
            self.fifo.append(row)
            if self._members is not None:
                self._members[gid].append(self._position)
                self._position += 1
            if len(self.fifo) > self.capacity:
                self._evict_oldest(undo)
        extra_evictions = 0
        while trim and len(self.groups) > p["fit_capacity"]:
            self._evict_oldest(None)
            extra_evictions += 1
        if undo is not None and len(self.groups) > p["fit_capacity"]:
            error = CoverageError(self.coverage(), self.groups.values())
            undo.undo(self, n)
            raise error

        return extra_evictions

    def _evict_oldest(self, undo):
        old = self.fifo.popleft()
        g = self.groups[old.gid]
        if undo is not None:
            undo.remember(old.gid, g)
            undo.evicted.append(old)
        g.adjust(old, -1)
        if self._members is not None:
            self._members[old.gid].popleft()
        if not g.n:
            if self._members is not None:
                del self._members[old.gid]
            del self.groups[old.gid]
            bucket_groups = self.buckets.get(g.key, {})
            if (
                undo is not None
                and old.gid < undo.first_new_gid
                and old.gid in bucket_groups
            ):
                undo.removed_reps.append((g.key, old.gid))
            index = self._rep_index.get(g.key)
            if index is not None and old.gid in bucket_groups:
                index.discard(old.gid)
                if len(bucket_groups) == 1 or 2 * index.deleted >= index.used:
                    del self._rep_index[g.key]  # rebuild compactly on the next lookup
            bucket_groups.pop(old.gid, None)
            if not bucket_groups:
                self.buckets.pop(g.key, None)

    def _match(self, key, candidates, v, u):
        p = self.params
        best, high = None, -np.inf
        index = self._rep_index.get(key)
        if index is None:
            index = self._rep_index[key] = _Representatives(
                candidates, self.groups, len(v)
            )
        for j in range(0, index.used, 256):
            block = slice(j, min(j + 256, index.used))
            vectors = index.vectors[block]
            cos = np.clip(vectors @ v, -1.0, 1.0)
            if p["cosine_threshold"] == 1.0:
                # Even the dot product of a unit vector with itself can round below 1.
                cos[np.all(vectors == v, axis=1)] = 1.0
            scores = cos
            if p["similarity_mode"] == "continuous_time_cosine":
                lam = p["continuous_time_weight"]
                scores = (1 - lam) * cos + lam * np.cos(
                    np.pi / 2 * (u - index.times[block])
                )
            scores = np.where(cos >= p["cosine_threshold"], scores, -np.inf)
            if index.deleted:
                scores[~index.alive[block]] = -np.inf
            k = int(np.argmax(scores))
            if scores[k] >= p["cosine_threshold"] and scores[k] > high:
                best, high = int(index.ids[j + k]), scores[k]
        return best

    def coverage(self) -> dict:
        """N bank rows, M groups, K fit capacity, B fit rows, C guaranteed, E extra."""
        n, m, k = len(self.fifo), len(self.groups), self.params["fit_capacity"]
        b = min(k, m + math.floor(self.params["extra_keep_fraction"] * (n - m)))
        guaranteed = min(m, b, self.params["max_guaranteed_groups"])
        feasible = m <= k or self.params["overflow_policy"] == "keep"
        return dict(
            N=n, M=m, K=k, B=b, C=guaranteed, E=b - guaranteed, feasible=feasible
        )

    def check_coverage(self):
        c = self.coverage()
        if not c["feasible"]:
            raise CoverageError(c, self.groups.values())
        return c

    def validate_predictions(self, context, source, model_version):
        """Check action-time prediction provenance before resuming."""
        if context is None and not self.fifo and model_version == 0:
            return
        if (
            source != PREDICTION_SOURCE
            or context is None
            or not {"predicted_mc", "prediction_version"} <= context.keys()
        ):
            raise ValueError(
                "Cannot restore VIMC-Pro without archived action-time predictions and versions"
            )
        n = len(self.fifo)
        q = np.asarray(context["predicted_mc"], np.float64)
        versions = np.asarray(context["prediction_version"])
        if (
            q.shape != (n,)
            or versions.shape != (n,)
            or versions.dtype.kind not in "iu"
            or np.any(versions < 0)
            or np.any(versions >= model_version)
            or np.isinf(q).any()
            or np.any(np.isnan(q) != (versions == 0))
        ):
            raise ValueError("Invalid action-time prediction/version in checkpoint")

    def select(self, row_ids, returns, episode):
        c = self.check_coverage()
        if not c["N"]:
            raise ValueError("Empty bank has no fit context")
        row_ids, returns = np.asarray(row_ids), np.asarray(returns)
        if row_ids.shape != (c["N"],) or returns.shape != row_ids.shape:
            raise ValueError(
                "Selection requires row IDs and original returns aligned with the live FIFO"
            )
        groups = list(self.groups.values())  # increasing group ID
        means = np.array([g.weighted_sum / g.weight for g in groups])
        bias = np.array(
            [
                (g.paired_return_sum - g.paired_prediction_sum) / g.paired_weight
                if g.paired_weight
                else np.nan
                for g in groups
            ]
        )
        p, avg = probabilities(bias, c["M"])
        seed = self.params["selection_seed"]
        guaranteed = np.ones(c["M"], dtype=bool)
        if c["C"] < c["M"]:
            # Stable sort after shuffling breaks ties independently of PER and row draws.
            shuffled = stream(seed, episode, 0, 2).permutation(c["M"])
            last = np.array([g.last_selected_episode for g in groups])
            order = shuffled[np.argsort(last[shuffled], kind="stable")]
            guaranteed[order[c["C"] :]] = False
        quotas = quota(p, c["E"], stream(seed, episode, 0, 0), guaranteed)
        # Build once on cold start/restore. Append and FIFO removal maintain each
        # deque in row order, so the next fit doesn't sort the bank by group again.
        if self._members is None:
            self._members = {gid: deque() for gid in self.groups}
            for position, row in enumerate(self.fifo):
                self._members[row.gid].append(position)
            self._position = len(self.fifo)
        base = self._position - len(self.fifo)
        selected = np.empty(c["B"], dtype=np.intp)
        selected_groups = np.empty(c["B"], dtype=np.intp)
        offset = 0
        groups_audit = []
        mode = self.params["within_group"]
        for j, (gid, g) in enumerate(self.groups.items()):
            v = g.paired_weight
            groups_audit.append(
                dict(
                    gid=gid,
                    n=g.n,
                    W=g.weight,
                    mu=float(means[j]),
                    paired_rows=g.paired_n,
                    paired_weight=v,
                    paired_return_sum=g.paired_return_sum,
                    paired_prediction_sum=g.paired_prediction_sum,
                    paired_mu=g.paired_return_sum / v if v else None,
                    mu_Q=g.paired_prediction_sum / v if v else None,
                    b=float(bias[j]) if v else None,
                    p=float(p[j]),
                    guaranteed=bool(guaranteed[j]),
                    m=int(quotas[j]),
                )
            )
            if not quotas[j]:
                continue
            stop = offset + quotas[j]
            positions = self._members[gid]
            if g.n == 1:
                selected[offset:stop] = positions[0] - base
            elif quotas[j] == 1 and mode in ("uniform_raw", "mean_label"):
                # Shuffle offsets with exactly the same RNG as permutation(ix).
                position = stream(seed, episode, gid, 1).permutation(g.n)[0]
                selected[offset] = positions[int(position)] - base
            else:
                ix = np.fromiter(positions, dtype=np.intp, count=g.n)
                ix -= base
                if quotas[j] % g.n == 0:
                    # Whole cycles have the same multiplicities after the final stable sort.
                    selected[offset:stop].reshape(-1, g.n)[:] = ix
                else:
                    selected[offset:stop] = draw(
                        ix,
                        returns,
                        means[j],
                        quotas[j],
                        mode,
                        stream(seed, episode, gid, 1),
                    )
            selected_groups[offset:stop] = j
            offset = stop
        assert offset == c["B"]
        order = np.argsort(row_ids[selected], kind="stable")
        selected = selected[order]
        labels = (
            means[selected_groups[order]] if mode == "mean_label" else returns[selected]
        )
        repeats = np.bincount(selected, minlength=c["N"])
        unique = int(np.count_nonzero(repeats))
        audit = dict(
            **c,
            prediction_source=PREDICTION_SOURCE,
            predicted_rows=sum(g.paired_n for g in groups),
            mean_abs_bias=avg,
            covered_groups=int(np.count_nonzero(np.bincount(selected_groups))),
            unique_rows=unique,
            repeat_positions=len(selected) - unique,
            max_multiplicity=int(repeats.max()),
            mean_label_positions=len(selected) if mode == "mean_label" else 0,
            changed_label_positions=int(np.count_nonzero(labels != returns[selected]))
            if mode == "mean_label"
            else 0,
            zero_norm_rows_seen=self.zero_rows,
            groups=groups_audit,
            selected_ids=row_ids[selected].tolist(),
        )
        return selected, labels, audit


def stream(seed, episode, group, purpose):
    return np.random.default_rng(
        np.random.SeedSequence([seed, episode, group, purpose])
    )


def probabilities(
    bias: np.ndarray | None, count: int
) -> tuple[np.ndarray, float | None]:
    """Normalize absolute paired return errors, with uniform mass when all are unknown or zero."""
    if bias is not None and np.isinf(bias).any():
        raise ValueError("Nonfinite paired bias")
    known = np.isfinite(bias) if bias is not None else np.zeros(count, dtype=bool)
    if not known.any():
        return np.full(count, 1 / count), None
    d = np.where(known, np.abs(bias), 0.0)
    scale = d.max()
    if scale == 0:
        return np.full(count, 1 / count), 0.0
    d /= scale
    avg = float(np.mean(d[known]))
    scores = d / (d + avg)
    return scores / scores.sum(), float(avg * scale)


def quota(
    p: np.ndarray, extra: int, rng: np.random.Generator, guaranteed=1
) -> np.ndarray:
    """Round fractional allocations with one random offset while preserving the total."""
    expected = extra * p
    base = np.floor(expected).astype(int)
    left = int(extra - base.sum())
    if left:
        cumulative = np.cumsum(expected - base)
        # Scale to exactly L while keeping zero-width intervals at zero.
        probes = (np.arange(left) + rng.random()) * (cumulative[-1] / left)
        # An offset just below one can round the last probe up to the excluded endpoint.
        probes = np.minimum(probes, np.nextafter(cumulative[-1], 0.0))
        hits = np.searchsorted(cumulative, probes, side="right")
        np.add.at(base, hits, 1)
    assert base.sum() == extra and np.all(base >= 0)
    return base + guaranteed


def draw(ix, returns, mean, count, mode, rng):
    if mode == "nearest_mean_cycle_raw":
        ix = rng.permutation(ix)
        distance = np.abs(returns[ix] - mean)
        if count == 1:
            k = np.argmin(distance)  # first in the seeded permutation wins ties
            return ix[k : k + 1]
        seq = ix[np.argsort(distance, kind="stable")]
        return seq[:count] if count <= len(ix) else np.resize(seq, count)

    if mode != "alternate_sides_raw" and count <= len(ix):
        return rng.permutation(ix)[:count]

    if mode == "alternate_sides_raw":
        values = returns[ix]
        delta = values - mean
        tol = 1e-12 * max(1.0, np.abs(values).max())
        if np.all(np.abs(delta) <= tol):
            result = np.empty(count, dtype=ix.dtype)
            for start in range(0, count, len(ix)):
                part = result[start : start + len(ix)]
                rng.integers(2)  # preserve the seeded starting-side draw
                part[:] = rng.permutation(ix)[: len(part)]
            return result
        positive, negative = ix[delta > tol], ix[delta < -tol]
        equal = ix[np.abs(delta) <= tol]
        pairs = min(len(positive), len(negative))

    result = np.empty(count, dtype=ix.dtype)
    for start in range(0, count, len(ix)):
        part = result[start : start + len(ix)]
        if mode != "alternate_sides_raw":
            part[:] = rng.permutation(ix)[: len(part)]
            continue
        a, b = rng.permutation(positive), rng.permutation(negative)
        if rng.integers(2):
            a, b = b, a
        paired = min(2 * pairs, len(part))
        part[:paired:2] = a[: (paired + 1) // 2]
        part[1:paired:2] = b[: paired // 2]
        if paired < len(part):
            tail = rng.permutation(np.concatenate((a[pairs:], b[pairs:], equal)))
            part[paired:] = tail[: len(part) - paired]
    return result
