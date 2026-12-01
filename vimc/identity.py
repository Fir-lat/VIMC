"""Stable names and content hashes used by both experiment runners."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def portable(value):
    """Express paths inside this checkout relative to its root."""
    if isinstance(value, dict):
        return {k: portable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v) for v in value]
    if isinstance(value, str) and Path(value).is_absolute():
        return (
            Path(value).relative_to(ROOT).as_posix()
            if Path(value).is_relative_to(ROOT)
            else value
        )
    return value


def package_hashes() -> dict[str, str]:
    package = ROOT / "vimc"
    return {p.relative_to(package).as_posix(): sha256(p) for p in package.rglob("*.py")}
