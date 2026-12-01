"""Pinned Jumanji dynamics and native viewers; only RGB reaches the learner."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MPLBACKEND", "Agg")
import hashlib
import importlib
import io
import time
import numpy as np
from collections import OrderedDict

COMMIT = "be60de60db789cb708224523ced5271294584a6a"


class NativeGame:
    records_frames = True
    identity_field = None
    sort_identity = False

    def instance_identity(self, seed):
        if self.identity_field is None:
            data = f"stream:{seed}".encode()
        else:
            value = np.asarray(getattr(self.state, self.identity_field))
            data = (np.sort(value) if self.sort_identity else value).tobytes()
        return hashlib.sha256(data).hexdigest()

    def make_native(self):
        game = self.game
        category, cls, viewer, horizon, _ = SPECS[game]
        base = f"jumanji.environments.{category}.{game}"
        env_cls = getattr(importlib.import_module(base + ".env"), cls)
        view_cls = getattr(importlib.import_module(base + ".viewer"), viewer)
        kw, vk = self.native_options(base, horizon, cls)
        return env_cls(viewer=view_cls(**vk), **kw)

    def native_options(self, base, horizon, cls):
        return {}, {"render_mode": "rgb_array"}

    def on_reset(self):
        pass

    def before_action(self, action):
        pass

    def after_action(self, reward):
        pass

    def action_index(self, action):
        return action

    def __init__(self, cfg, vision=None):
        import jax
        from .vision import DinoVision

        if jax.default_backend() != "cpu":
            raise RuntimeError("Jumanji must use CPU without hiding PyTorch CUDA")
        self.cfg, self.game = cfg, cfg["game"]
        self.native = self.make_native()
        self.viewer = getattr(
            self.native, "_viewer", getattr(self.native, "_env_viewer", None)
        )
        if self.viewer is None:
            raise ValueError("Native viewer is missing")
        if self.game == "pac_man" and cfg.get("fast_pacman_pixels", False):
            from .pacman_pixels import install

            install(self.viewer)
        self.reset_native, self.step_native = (
            jax.jit(self.native.reset),
            jax.jit(self.native.step),
        )
        self.vision = vision or DinoVision(
            cfg["vision_path"], cfg["device"], cache_size=256
        )
        self.timings = dict(render=0.0, vision=0.0, dynamics=0.0)
        self.frames = []
        self._native_cache = OrderedDict()
        self._native_cache_bytes = 0
        self.cache_hits = self.cache_misses = 0

    def _render_key(self):
        import jax

        # None of the pinned static viewers reads the RNG key or step_count.
        # All other State fields are retained, including hidden ones, conservatively.
        digest = hashlib.sha256()
        fields = {
            k: v for k, v in vars(self.state).items() if k not in ("key", "step_count")
        }
        for value in jax.tree_util.tree_leaves(fields):
            value = np.asarray(value)
            digest.update(repr((value.shape, value.dtype.str)).encode())
            digest.update(value.tobytes())
        return digest.digest()

    def _observe(self):
        from PIL import Image

        start = time.monotonic()
        key = self._render_key() if self.cfg.get("fast_native_frames", False) else None
        if key is not None and key in self._native_cache:
            png, visual = self._native_cache[key]
            self._native_cache.move_to_end(key)
            self.frames.append(png)
            self.cache_hits += 1
            self.timings["render"] += time.monotonic() - start
            return self._features(visual)
        # Native constrained-layout figures otherwise retain history-dependent pixel geometry.
        # Recreate the native canvas; preserve every drawing instruction and default layout.
        self.viewer.close()
        rgb = np.asarray(self.viewer.render(self.state))
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
            raise ValueError("Native viewer did not return RGB/RGBA uint8")
        stream = io.BytesIO()
        image = Image.fromarray(rgb).convert("RGB")
        image.save(stream, format="PNG", compress_level=1)
        png = stream.getvalue()
        self.frames.append(png)
        self.timings["render"] += time.monotonic() - start
        start = time.monotonic()
        visual = (
            self.vision.encode_image(image)
            if self.cfg.get("fast_native_frames", False)
            else self.vision.encode(png)
        )
        self.timings["vision"] += time.monotonic() - start
        if key is not None:
            self.cache_misses += 1
            self._native_cache[key] = (png, visual.copy())
            self._native_cache_bytes += len(png) + visual.nbytes
            while (
                len(self._native_cache) > 4096
                or self._native_cache_bytes > 256 * 1024**2
            ):
                _, (old_png, old_visual) = self._native_cache.popitem(last=False)
                self._native_cache_bytes -= len(old_png) + old_visual.nbytes
        return self._features(visual)

    def _features(self, visual):
        return np.concatenate(
            (
                visual,
                np.array(
                    [max(0.0, 1 - self.step_count / self.cfg["max_steps"])], np.float32
                ),
            )
        )

    def reset(self, level, seed):
        import jax

        self.level = level
        self.step_count = self.invalid = self.reward_sum = 0
        self.lines = self.repeat_actions = self.repeat_states = self.ghosts_eaten = 0
        self.first_click_mine = False
        self.last_invalid = False
        self.death_reason = None
        self.frames, self.visited = [], set()
        start = time.monotonic()
        self.state, self.ts = self.reset_native(jax.random.PRNGKey(level["seed"]))
        jax.block_until_ready(self.state)
        if self.instance_identity(level["seed"]) != level["identity"]:
            raise ValueError("Fixed instance changed")
        # Initial instance is fixed. Subsequent stochastic dynamics have a separate stream.
        stream = level.get("process_seed", seed)
        if hasattr(self.state, "key"):
            self.state.key = jax.random.PRNGKey(stream)
        self.initial_state = self.state
        self.on_reset()
        self.timings["dynamics"] += time.monotonic() - start
        return self._observe(), dict(
            reset_native_steps=0, reset_reward=0.0, level_id=level["id"]
        )

    def step(self, action):
        import jax

        if self.step_count >= self.cfg["max_steps"]:
            raise ValueError("Exhausted decision budget")
        import jax.numpy as jnp

        if not 0 <= action < SPECS[self.game][4]:
            raise ValueError("Action outside declared action space")
        index = self.action_index(action)
        native_action = (action,) if self.game == "cleaner" else index
        decoded = jnp.asarray(native_action, dtype=jnp.int32)
        mask = getattr(self.ts.observation, "action_mask", None)
        if mask is not None:
            self.last_invalid = not bool(np.asarray(mask)[index])
            self.invalid += int(self.last_invalid)
        self.before_action(action)
        start = time.monotonic()
        self.state, self.ts = self.step_native(self.state, decoded)
        jax.block_until_ready(self.state)
        self.timings["dynamics"] += time.monotonic() - start
        self.step_count += 1
        reward = float(self.ts.reward)
        self.reward_sum += reward
        self.after_action(reward)
        terminal = bool(self.ts.last())
        truncated = self.step_count >= self.cfg["max_steps"] and not terminal
        info = self.metrics()
        return self._observe(), reward, terminal, truncated, dict(info, native_steps=1)

    def metrics(self):
        result = dict(
            invalid_actions=self.invalid,
            invalid_action_rate=self.invalid / max(1, self.step_count),
            success=False,
        )
        return result

    def close(self):
        self.viewer.close()


class Minesweeper(NativeGame):
    spec = ("logic", "Minesweeper", "MinesweeperViewer", 32, 36)
    identity_field = "flat_mine_locations"
    sort_identity = True

    def metrics(self):
        result = super().metrics()
        safe = int(self.reward_sum)
        result.update(
            safe_revealed=safe,
            safe_fraction=safe / 32,
            success=safe == 32,
            first_click_mine=self.first_click_mine,
            repeated_actions=self.repeat_actions,
            repeated_action_rate=self.repeat_actions / max(1, self.step_count),
        )
        return result

    def action_index(self, action):
        return (action // 6, action % 6)

    def native_options(self, base, horizon, cls):
        kw, vk = super().native_options(base, horizon, cls)
        gen = importlib.import_module(base + ".generator").UniformSamplingGenerator
        kw["generator"] = gen(num_rows=6, num_cols=6, num_mines=4)
        vk.update(num_rows=6, num_cols=6)
        return kw, vk

    def before_action(self, action):
        mine = action in np.asarray(self.state.flat_mine_locations).tolist()
        self.repeat_actions += int(np.asarray(self.state.board).ravel()[action] >= 0)
        if self.step_count == 0:
            self.first_click_mine = bool(mine)
        if mine:
            self.death_reason = "mine"


class Tetris(NativeGame):
    spec = ("packing", "Tetris", "TetrisViewer", 128, 24)

    def metrics(self):
        result = super().metrics()
        result.update(
            score=float(self.state.score),
            lines=self.lines,
            valid_placements=self.step_count - self.invalid,
        )
        return result

    def action_index(self, action):
        return (action // 6, action % 6)

    def native_options(self, base, horizon, cls):
        kw, vk = super().native_options(base, horizon, cls)
        kw.update(num_rows=10, num_cols=6, time_limit=horizon)
        vk.update(num_rows=10, num_cols=6)
        return kw, vk

    def after_action(self, reward):
        if not self.last_invalid:
            self.lines += (0, 40, 100, 300, 1200).index(int(reward))


class Cleaner(NativeGame):
    spec = ("routing", "Cleaner", "CleanerViewer", 72, 4)
    identity_field = "grid"

    def metrics(self):
        result = super().metrics()
        from jumanji.environments.routing.cleaner.constants import DIRTY, WALL

        grid = np.asarray(self.state.grid)
        result.update(
            coverage=1
            - np.count_nonzero(grid == DIRTY) / np.count_nonzero(grid != WALL),
            success=not np.any(grid == DIRTY),
        )
        result.update(
            wall_collision_rate=self.invalid / max(1, self.step_count),
            repeat_visit_rate=self.repeat_states / max(1, self.step_count),
        )
        return result

    def action_index(self, action):
        return (0, action)

    def native_options(self, base, horizon, cls):
        kw, vk = super().native_options(base, horizon, cls)
        gen = importlib.import_module(base + ".generator").RandomGenerator
        kw["generator"] = gen(num_rows=6, num_cols=6, num_agents=1)
        kw["time_limit"] = horizon
        vk["name"] = cls
        kw["penalty_per_timestep"] = 0.5
        return kw, vk

    def on_reset(self):
        self.visited.add(np.asarray(self.state.agents_locations).tobytes())

    def after_action(self, reward):
        identity = np.asarray(self.state.agents_locations).tobytes()
        self.repeat_states += int(identity in self.visited)
        self.visited.add(identity)


class Maze(NativeGame):
    spec = ("routing", "Maze", "MazeEnvViewer", 50, 4)
    identity_field = "walls"

    def metrics(self):
        result = super().metrics()
        result["success"] = bool(
            self.state.agent_position == self.state.target_position
        )
        result["wall_collision_rate"] = self.invalid / max(1, self.step_count)
        return result

    def native_options(self, base, horizon, cls):
        kw, vk = super().native_options(base, horizon, cls)
        gen = importlib.import_module(base + ".generator").RandomGenerator
        kw["generator"] = gen(num_rows=6, num_cols=6)
        kw["time_limit"] = horizon
        vk["name"] = cls
        return kw, vk


class PacMan(NativeGame):
    spec = ("routing", "PacMan", "PacManViewer", 256, 5)
    cli_name = "pacman"

    def metrics(self):
        result = super().metrics()
        result.update(
            score=float(self.state.score),
            pellets_eaten=self.initial_pellets - int(self.state.pellets),
            pellet_fraction=(self.initial_pellets - int(self.state.pellets))
            / self.initial_pellets,
            ghosts_eaten=self.ghosts_eaten,
            success=int(self.state.pellets) == 0,
        )
        return result

    def native_options(self, base, horizon, cls):
        kw, vk = super().native_options(base, horizon, cls)
        kw["time_limit"] = horizon
        vk["name"] = "Pacman"
        return kw, vk

    def on_reset(self):
        self.initial_pellets = int(self.state.pellets)

    def after_action(self, reward):
        self.ghosts_eaten += int(reward // 200)


GAME_TYPES = dict(
    cleaner=Cleaner, maze=Maze, minesweeper=Minesweeper, tetris=Tetris, pac_man=PacMan
)
SPECS = {key: game.spec for key, game in GAME_TYPES.items()}
GAME_FLAGS = {getattr(game, "cli_name", key): key for key, game in GAME_TYPES.items()}


def JumanjiVisual(cfg, vision=None) -> NativeGame:
    return GAME_TYPES[cfg["game"]](cfg, vision)
