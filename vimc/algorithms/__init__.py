"""Registry of published methods and their shared implementations."""

from dataclasses import dataclass
from importlib import import_module

VIMC = "VIMC"
VIMC_PRO = "VIMC-Pro"


@dataclass(frozen=True)
class Method:
    label: str
    implementation: str
    uses_weights: bool = False
    driving_campaign: bool = False


REGISTRY = {
    VIMC: Method(VIMC, "context.ContextAgent", True, True),
    VIMC_PRO: Method(VIMC_PRO, "context.ContextAgent", True, True),
    "icr_nd": Method("ICR-RL", "context.ContextAgent", True),
    "knn_td": Method("KNN-TD", "knn_td.KNNTDAgent"),
    "extratrees_mc": Method("ExtraTrees-MC", "context.ContextAgent"),
    "dqn": Method("DQN", "sb3.SB3Agent"),
    "rainbow": Method("Rainbow", "rainbow.RainbowAdapter"),
    "ppo": Method("PPO", "sb3.SB3Agent"),
    "trpo": Method("TRPO", "sb3.SB3Agent"),
}


def make_agent(cfg: dict):
    """Load only the backend used by this experiment."""
    key = cfg["algorithm"]
    if key not in REGISTRY:
        raise ValueError(f"Unknown algorithm {key}")
    module, name = REGISTRY[key].implementation.split(".")
    return getattr(import_module("." + module, __package__), name)(cfg)
