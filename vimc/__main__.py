import traceback
import argparse
import os
import itertools
import sys
from pathlib import Path

from .assets import ROOT, model_path

from .envs.jumanji import GAME_FLAGS
from .profiles import discrete_smoke
from .config import ENVIRONMENTS, METHODS, WEIGHTED_METHODS


def main():
    parser = argparse.ArgumentParser(description="VIMC main experiments")
    parser.add_argument("--env", choices=(*ENVIRONMENTS, "all"), required=True)
    parser.add_argument("--method", choices=(*METHODS, "all"), required=True)
    parser.add_argument(
        "--seed", choices=[str(i) for i in range(8)] + ["all"], default="0"
    )
    parser.add_argument("--profile", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    import torch

    if sys.version_info[:3] != (3, 11, 8) or torch.__version__.split("+")[0] != "2.7.1":
        parser.error(
            "Install Python 3.11.8 and torch 2.7.1 from the release requirements"
        )
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")
    torch.set_num_threads(1)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    envs = ENVIRONMENTS if args.env == "all" else [args.env]
    methods = METHODS if args.method == "all" else [args.method]
    seeds = range(8) if args.seed == "all" else [int(args.seed)]
    failures = []
    for env, method, seed in itertools.product(envs, methods, seeds):
        try:
            run_one(args, env, method, seed, device)
        except Exception:
            if len(envs) * len(methods) * len(seeds) == 1:
                raise
            failures.append((env, method, seed))
            traceback.print_exc()
    if failures:
        raise SystemExit(f"Failed runs (environment, method, seed): {failures}")


def run_one(args, env, method, seed, device):
    output = args.output.resolve() / args.profile / env / method / f"seed-{seed}"
    if METHODS[method] in WEIGHTED_METHODS:
        model_path()
    if env == "donkey":
        from .driving import run_driving

        run_driving(method, seed, args.profile, device, output)
    else:
        from .config import read_config
        from .runner import run

        game = GAME_FLAGS.get(env, env)
        cfg = read_config(ROOT / "configs" / f"{game}.json", METHODS[method], seed)
        cfg.update(
            method=method,
            device=device,
            optimizer_device=device,
            profile=args.profile,
        )
        if args.profile == "smoke":
            discrete_smoke(cfg)
        run(cfg, output)


if __name__ == "__main__":
    main()
