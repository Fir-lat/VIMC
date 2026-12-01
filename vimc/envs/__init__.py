"""Interface used by the discrete rollout collector."""

from typing import Protocol
import numpy as np


class VisualEnvironment(Protocol):
    cfg: dict

    def reset(self, level: dict, seed: int) -> tuple[np.ndarray, dict]: ...
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]: ...
    def close(self) -> None: ...
