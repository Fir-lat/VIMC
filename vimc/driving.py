from .algorithms import REGISTRY
import json
import os
import platform
import subprocess
from types import SimpleNamespace

from .profiles import driving_smoke
from .assets import ROOT


def run_driving(method, seed, profile, device, output):
    from .config import METHODS, preprocessing_defaults

    key = METHODS[method]
    shared = REGISTRY[key].driving_campaign
    path = ROOT / "configs/donkey" / f"{key}.json"
    cfg = json.loads(path.read_text())
    if cfg["algorithm"] != key:
        raise ValueError(
            f"{path.name} declares an unexpected algorithm: {cfg['algorithm']!r}"
        )
    if platform.system() == "Darwin" and not (output / "DONE.json").exists():
        instance = os.environ.get("VIMC_LIMA_INSTANCE", "vimc-warren")
        subprocess.run(
            [
                "limactl",
                "shell",
                "--start",
                "--tty=false",
                "--workdir=/tmp",
                instance,
                "true",
            ],
            check=True,
        )
    preprocessing_defaults(cfg)
    cfg.update(seed=seed, device=device, method=method, profile=profile)
    expert = cfg["warm_start" if shared else "expert"]
    expert["manifest"] = str(ROOT / expert["manifest"])
    weights = ROOT / "assets/tabpfn/tabpfn-v3.5-20260909.safetensors"
    vision = ROOT / "assets/dinov3"
    if "model_path" in cfg:
        cfg["model_path"] = str(weights)
    work = output / "players"
    args = SimpleNamespace(
        output=output,
        config=cfg,
        model_path=weights,
        vision_path=vision,
        simulator_sha256=cfg["environment"]["simulator_sha256"],
        native=None,
        simulator=None,
        local_work=work,
        work=work,
        lane=0,
        renderer="llvmpipe",
        vision=vision,
    )
    if profile == "smoke":
        driving_smoke(cfg, shared)
    if shared:
        from .donkey.trainer import Campaign

        cfg["tabpfn"].update(random_state=seed, device=device)
        cfg["reset"]["seeds"] = [
            seed * 100000 + i for i in range(cfg["total_training_episodes"])
        ]
        Campaign(args).run()
    else:
        from .donkey.run_baseline import run

        run(cfg, args)
