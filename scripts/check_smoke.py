"""Check the final evaluations produced by 'python -m vimc --profile smoke'."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vimc.profiles import SMOKE_EPISODES, DONKEY_FINAL_SEEDS, SMOKE_EVALUATION_LEVELS
from vimc.config import ENVIRONMENTS, METHODS


def read(path):
    return json.loads(path.read_text())


def check_run(path, env, method, seed):
    done = read(path / "DONE.json")
    shared = env == "donkey" and method in ("VIMC", "VIMC-Pro")
    config = read(path / ("identity.json" if shared else "run.json"))["config"]
    if (config["profile"], config["method"], config["seed"]) != ("smoke", method, seed):
        raise ValueError(f"{path} has a different configuration")
    if done.get("episodes", done.get("training_episodes")) != SMOKE_EPISODES:
        raise ValueError(f"{path} did not complete four training episodes")
    if env == "donkey":
        result = read(path / f"evaluations/{SMOKE_EPISODES:04d}.json")
        if result.get("reset_seeds", result.get("seeds")) != list(DONKEY_FINAL_SEEDS):
            raise ValueError(f"{path} has an unexpected final seed")
        results = [result]
    else:
        results = [
            read(path / f"evaluations/final_{split}.json")
            for split in ("train", "test")
        ]
        if any(r["context_updates"] or r["gradient_updates"] for r in results):
            raise ValueError(f"{path} updated its policy during evaluation")
    for result in results:
        if len(result["records"]) != (
            len(DONKEY_FINAL_SEEDS) if env == "donkey" else SMOKE_EVALUATION_LEVELS
        ) or not math.isfinite(result["records"][0]["reward"]):
            raise ValueError(f"{path} has an incomplete final evaluation")
    return sum(len(r["records"]) for r in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    evaluations = 0
    for env in ENVIRONMENTS:
        for method in METHODS:
            path = args.output / "smoke" / env / method / f"seed-{args.seed}"
            evaluations += check_run(path, env, method, args.seed)
        print(f"{env}: {len(METHODS)} completed training and evaluation runs")
    print(
        f"{len(ENVIRONMENTS) * len(METHODS)} combinations; {evaluations} final evaluation episodes"
    )


if __name__ == "__main__":
    main()
