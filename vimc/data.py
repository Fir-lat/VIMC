from collections import Counter
from pathlib import Path
import json
import numpy as np


from .identity import sha256


def load_dataset(directory, expected_fingerprint=None):
    root = Path(directory)
    fingerprint = sha256(root / "SHA256SUMS")
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ValueError("Dataset version differs from the frozen configuration")
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if root.resolve() not in path.parents or sha256(path) != digest:
            raise ValueError(f"Dataset checksum/path mismatch: {relative}")
    if (root / "jumanji.json").exists():
        return load_jumanji(root, fingerprint)
    manifest = json.loads((root / "manifest.json").read_text())
    return load_minigrid_navigation(root, fingerprint, manifest)


def level_schedule(levels, count, seed):
    rng = np.random.default_rng(seed)
    order = []
    while len(order) < count:
        order.extend(rng.permutation(len(levels)).tolist())
    return [levels[i] for i in order[:count]]


def probe_schedule(levels, count, seed):
    if count > len(levels):
        raise ValueError("Probe count exceeds training pool")
    return level_schedule(levels, count, seed + 1000000)


def load_jumanji(root, fingerprint):
    meta = json.loads((root / "jumanji.json").read_text())
    if "  jumanji.json" not in (root / "SHA256SUMS").read_text():
        raise ValueError("Jumanji metadata must be pinned")
    result = {"fingerprint": fingerprint}
    seen = set()
    for split, count in (("train", 64), ("test", 32)):
        records = json.loads((root / (split + ".json")).read_text())
        if len(records) != count or any(r["split"] != split for r in records):
            raise ValueError("Jumanji split changed")
        for r in records:
            key = r["seed"] if meta["split_kind"] == "random_stream" else r["identity"]
            if key in seen:
                raise ValueError("Jumanji instance/stream overlap")
            seen.add(key)
        result[split] = records
    return result


def load_minigrid_navigation(root, fingerprint, manifest):
    if (
        manifest.get("status") != "USER_APPROVED_FOR_TRAINING"
        or manifest.get("train") != 64
        or manifest.get("test") != 32
    ):
        raise ValueError("MiniGrid navigation split is not the approved64/32 version")
    if "  manifest.json" not in (root / "SHA256SUMS").read_text():
        raise ValueError("MiniGrid navigation manifest must be checksum-pinned")
    splits = {}
    seen = set()
    local_seen = set()
    ids = set()
    for split, expected in (
        ("train", {3: 22, 4: 22, 5: 20}),
        ("test", {3: 11, 4: 11, 5: 10}),
    ):
        records = [
            json.loads(line)
            for line in (root / (split + ".jsonl")).read_text().splitlines()
        ]
        if Counter(row["optimal_steps"] for row in records) != expected:
            raise ValueError("MiniGrid navigation fixed length quotas changed")
        for row in records:
            if row["split"] != split or row["env_id"] != "MiniGrid-FourRooms-v0":
                raise ValueError("MiniGrid navigation environment/split changed")
            if (
                row["canonical_hash"] in seen
                or row["local_task_hash"] in local_seen
                or row["level_id"] in ids
            ):
                raise ValueError(
                    "MiniGrid navigation duplicate full/local layout or ID"
                )
            if not isinstance(row["seed"], int) or row["seed"] < 0:
                raise ValueError("MiniGrid navigation invalid seed")
            seen.add(row["canonical_hash"])
            local_seen.add(row["local_task_hash"])
            ids.add(row["level_id"])
        splits[split] = [
            dict(
                id=row["level_id"], env_id=row["env_id"], seed=row["seed"], split=split
            )
            for row in records
        ]
    splits["fingerprint"] = fingerprint
    return splits
