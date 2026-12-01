from pathlib import Path
import hashlib
import io
import json
import numpy as np
from .vision import DinoVision


class MiniGridNative:
    def __init__(self):
        import minigrid

        if minigrid.__version__ != "2.3.1":
            raise ValueError("Native MiniGrid must use the audited 2.3.1 source")
        self.env = None
        self.started = False

    def start(self):
        self.started = True

    def _frame(self):
        from PIL import Image

        frame = self.env.get_frame(highlight=True, tile_size=32, agent_pov=False)
        buffer = io.BytesIO()
        Image.fromarray(frame).save(buffer, format="PNG")
        return buffer.getvalue()

    def reset(self, level, seed):
        from minigrid.envs.fourrooms import FourRoomsEnv

        if self.env is not None:
            self.env.close()
        if level["env_id"] != "MiniGrid-FourRooms-v0":
            raise ValueError("Unknown MiniGrid environment")
        self.env = FourRoomsEnv(render_mode="rgb_array")
        self.env.reset(seed=int(level["seed"]))
        if self.env.max_steps != 100 or self.env.action_space.n != 7:
            raise ValueError("MiniGrid native step/reward protocol changed")
        png, reward, term, trunc, info, _ = self.step(6)
        if term or trunc or reward != 0 or self.env.step_count != 1:
            raise ValueError("MiniGrid initialization action changed")
        return png, info

    def step(self, action):
        if action not in range(7):
            raise ValueError("MiniGrid action must be 0..6")
        _, reward, term, trunc, _ = self.env.step(int(action))
        return (
            self._frame(),
            float(reward),
            bool(term),
            bool(trunc),
            {"success": bool(term and reward > 0)},
            1,
        )

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
        self.started = False
        return []


class MiniGridVisual:
    def __init__(self, cfg, backend=None, vision=None):
        self.cfg = cfg
        self.backend = backend or MiniGridNative()
        self.vision = vision or DinoVision.from_config(cfg)
        self.started = False
        self.step_count = 0
        raw = Path(cfg["sandbox_audit"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != cfg["sandbox_audit_sha256"]:
            raise ValueError("MiniGrid audit checksum changed")
        self.audit = json.loads(raw)
        if not self.audit.get("complete") or len(self.audit["levels"]) != cfg.get(
            "dataset_levels", 384
        ):
            raise ValueError(
                "MiniGrid requires complete sandbox verification for its configured dataset"
            )

    def features(self, png):
        # Preserve the full rectangular board before the common DINO preprocessing.
        from PIL import Image

        with Image.open(io.BytesIO(png)) as image:
            image = image.convert("RGB")
            side = max(image.size)
            canvas = Image.new("RGB", (side, side), (0, 0, 0))
            canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
            buffer = io.BytesIO()
            canvas.save(buffer, format="PNG")
        return np.concatenate(
            (
                self.vision.encode(buffer.getvalue()),
                np.array(
                    [max(0, 1 - self.step_count / self.cfg["max_steps"])], np.float32
                ),
            )
        )

    def reset(self, level, seed):
        from PIL import Image

        if not self.started:
            self.backend.start()
            self.started = True
        self.step_count = 0
        png, info = self.backend.reset(level, seed)
        with Image.open(io.BytesIO(png)) as image:
            digest = hashlib.sha256(
                np.asarray(image.convert("RGB")).tobytes()
            ).hexdigest()
        record = self.audit["levels"].get(level["id"])
        if (
            record is None
            or record["env_id"] != level["env_id"]
            or record["seed"] != level["seed"]
            or digest != record["initial_rgb_sha256"]
        ):
            raise RuntimeError("MiniGrid reset does not match the fixed audited board")
        return self.features(png), dict(
            reset_reward=0.0, reset_native_steps=1, level_id=level["id"]
        )

    def step(self, action):
        if action not in range(7) or self.step_count >= self.cfg["max_steps"]:
            raise ValueError("Invalid action or exhausted episode")
        png, reward, term, trunc, info, count = self.backend.step(action)
        self.step_count += 1
        trunc = bool(trunc or (self.step_count >= self.cfg["max_steps"] and not term))
        return (
            self.features(png),
            reward,
            term,
            trunc,
            dict(success=info["success"], native_steps=count),
        )

    def close(self):
        errors = self.backend.close()
        self.started = False
        if errors:
            raise RuntimeError("MiniGrid cleanup failed: " + str(errors))
