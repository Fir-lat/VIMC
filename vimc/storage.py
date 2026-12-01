from pathlib import Path
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import pickle
import random
import numpy as np


@contextmanager
def atomic_writer(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    try:
        with temp.open("wb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def atomic_bytes(path, value):
    with atomic_writer(path) as stream:
        stream.write(value)


def save_json(path, value, *, compact=False):
    format_options = (
        {"separators": (",", ":")} if compact else {"indent": 2, "sort_keys": True}
    )
    atomic_bytes(
        path, (json.dumps(value, allow_nan=False, **format_options) + "\n").encode()
    )


class _HashedWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, chunk):
        self.digest.update(chunk)
        return self.stream.write(chunk)


def save_pickle(path, value):
    with atomic_writer(path) as stream:
        writer = _HashedWriter(stream)
        pickle.dump(value, writer, protocol=5)
    return writer.digest.hexdigest()


def read_pickle(path, digest=None):
    with Path(path).open("rb") as stream:
        if digest is not None:
            checksum = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
            if checksum.hexdigest() != digest:
                raise ValueError("Checkpoint/trajectory checksum mismatch")
            stream.seek(0)
        return pickle.load(stream)


def save_pending(path: Path, value: dict) -> None:
    """Publish payload and checksum with one rename."""
    with atomic_writer(path) as stream:
        stream.write(bytes(32))
        writer = _HashedWriter(stream)
        pickle.dump(value, writer, protocol=5)
        stream.seek(0)
        stream.write(writer.digest.digest())


def read_pending(path: Path) -> dict:
    with path.open("rb") as stream:
        expected = stream.read(32)
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.digest() != expected:
            raise ValueError("Pending checkpoint checksum mismatch")
        stream.seek(32)
        return pickle.load(stream)


class Checkpoints:
    def __init__(self, root, fingerprint):
        self.root = Path(root)
        self.fingerprint = fingerprint

    def save(self, state):
        filename = f"checkpoint-{state['episode'] % 2}.pkl"
        state = dict(state, fingerprint=self.fingerprint)
        digest = save_pickle(self.root / filename, state)
        save_json(
            self.root / "latest.json",
            dict(file=filename, sha256=digest, fingerprint=self.fingerprint),
        )

    def load(self):
        pointer = self.root / "latest.json"
        if not pointer.exists():
            return None
        meta = json.loads(pointer.read_text())
        if meta["fingerprint"] != self.fingerprint or meta["file"] not in (
            "checkpoint-0.pkl",
            "checkpoint-1.pkl",
        ):
            raise ValueError(
                "Config, source, assets or dataset changed since checkpoint"
            )
        result = read_pickle(self.root / meta["file"], meta["sha256"])
        if result["fingerprint"] != self.fingerprint:
            raise ValueError("Checkpoint fingerprint mismatch")
        return result


@contextmanager
def run_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "run.lock").open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process owns run {root}") from error
        yield


def rng_state():
    import torch

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    import torch

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def seed_all(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
