from .envs.jumanji import GAME_FLAGS
from .algorithms import REGISTRY
from .algorithms.group_per import STRATEGY
from copy import deepcopy
from pathlib import Path
import json

REPO = Path(__file__).resolve().parents[1]
METHODS = {method.label: key for key, method in REGISTRY.items()}
ENVIRONMENTS = ("minigrid", *GAME_FLAGS, "donkey")

WEIGHTED_METHODS = {key for key, method in REGISTRY.items() if method.uses_weights}

ALGORITHMS = tuple(METHODS.values())


def read_config(
    path: str | Path, algorithm: str | None = None, seed: int | None = None
) -> dict:
    """Resolve a method against the common game settings and validate its dimensions."""
    cfg = json.loads(Path(path).read_text())
    name = algorithm or cfg.get("algorithm", "VIMC-Pro")
    if name not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {name}; choose from {ALGORITHMS}")
    result = deepcopy(cfg["common"])
    result.update(deepcopy(cfg["algorithms"][name]))
    result["algorithm"] = name
    if seed is not None:
        result["seed"] = seed
    for key in (
        "dataset",
        "vision_path",
        "model_path",
        "sandbox_config",
        "sandbox_audit",
    ):
        if result.get(key):
            value = Path(result[key]).expanduser()
            result[key] = str(value if value.is_absolute() else REPO / value)
    if result.get("context_strategy") == STRATEGY:
        configure_group_per(result)
    preprocessing_defaults(result)
    validate_config(result)
    return result


def configure_group_per(cfg):
    from .algorithms.group_per import PREDICTION_SOURCE, resolve, STRATEGY

    adapter = dict(cfg.get("group_adapter") or {})
    if cfg["env"] in ("minigrid", "jumanji") and cfg["features"] == 385:
        native = dict(
            version="dino_decision_v1",
            representation="frozen_dino_cls",
            visual_slice=[0, 384],
            clock="remaining",
        )
        if any(k in adapter and adapter[k] != v for k, v in native.items()):
            raise ValueError(
                "Grouping declaration differs from the native visual adapter"
            )
        adapter.update(native)
    elif not adapter:
        raise ValueError("No declared visual grouping adapter for this observation")
    cfg["context_strategy"] = STRATEGY
    adapter.setdefault("prediction_source", PREDICTION_SOURCE)
    cfg["group_adapter"] = adapter
    cfg["group_per"] = resolve(cfg)
    for option in ("reuse_frozen_weights",):
        if not isinstance(cfg.setdefault(option, True), bool):
            raise ValueError(f"{option} must be a boolean")
    return cfg


def preprocessing_defaults(cfg: dict) -> None:
    enabled = cfg.setdefault(
        "fast_numeric_preprocessing", cfg.get("context_strategy") == STRATEGY
    )
    if type(enabled) is not bool:
        raise ValueError("fast_numeric_preprocessing must be boolean")


def validate_config(cfg: dict) -> None:
    if cfg["algorithm"] not in ALGORITHMS or cfg["env"] not in ("minigrid", "jumanji"):
        raise ValueError("Unsupported algorithm/environment")
    for key in ("episodes", "max_steps", "features", "actions"):
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise ValueError(f"Invalid {key}")
    for key in ("eval_every", "probe_levels"):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ValueError(f"Invalid {key}")
    if cfg["eval_every"] and not cfg["probe_levels"]:
        raise ValueError("Enabled probes need at least one level")
    if cfg["env"] == "jumanji":
        from .envs.jumanji import SPECS

        actions = SPECS[cfg["game"]][4]
        if cfg["max_steps"] != SPECS[cfg["game"]][3] or cfg.get("renderer") != "native":
            raise ValueError("Jumanji native horizon/render contract changed")
    else:
        actions = 7
    if cfg["features"] != 385 or cfg["actions"] != actions:
        raise ValueError(
            "Expected DINO CLS384 + remaining time and the native environment action count"
        )
    if not 0 <= cfg["gamma"] <= 1:
        raise ValueError("Invalid gamma")
    if cfg.get("context_strategy") == STRATEGY:
        from .algorithms.group_per import resolve

        resolve(cfg)
    if cfg.get("budget", 1) <= 0:
        raise ValueError("Invalid context budget")
    if (
        cfg["algorithm"] in ("ppo", "trpo")
        and not cfg.get("rollout_steps")
        and cfg["rollout_episodes"] < 2
    ):
        raise ValueError("On-policy batches require at least two episodes")
    if cfg["algorithm"] in ("ppo", "trpo") and not cfg.get("rollout_steps"):
        if (
            cfg["episodes"] % cfg["rollout_episodes"]
            or cfg["eval_every"] % cfg["rollout_episodes"]
        ):
            raise ValueError(
                "Episode/evaluation budgets must align with complete on-policy batches"
            )
    if cfg["algorithm"] in ("rainbow", "dqn"):
        if cfg["learning_starts"] >= cfg["episodes"] * cfg["max_steps"]:
            raise ValueError(
                "Warmup reaches the entire decision budget; choose a meaningful run budget"
            )
    if cfg["algorithm"] == "rainbow" and cfg["vmin"] >= cfg["vmax"]:
        raise ValueError("Invalid C51 support")
