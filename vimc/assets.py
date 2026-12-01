"""Verify the locally supplied checkpoint before passing it to a learner."""

from .identity import sha256
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_SHA = "ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3"


@lru_cache(maxsize=16)
def _digest_at_revision(path, revision):
    return sha256(path)


def asset_digest(path):
    stat = path.stat()
    revision = (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
    )
    return _digest_at_revision(path, revision)


def model_path() -> Path:
    target = ROOT / "assets/tabpfn/tabpfn-v3.5-20260909.safetensors"
    if not target.is_file() or asset_digest(target) != WEIGHT_SHA:
        raise ValueError(
            f"Missing or invalid TabPFN checkpoint at {target}. See Setup in README.md."
        )
    return target
