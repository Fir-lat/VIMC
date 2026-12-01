"""Pure policy/data semantics for the Donkey shared-context MC experiment."""

from collections import deque
from io import BytesIO
import numpy as np
import torch
from PIL import Image

ACTIONS = np.asarray(
    [
        [0.0, 0.0, 1.0],
        [0.35, 0.0, 0.0],
        [0.35, -0.65, 0.0],
        [0.35, 0.65, 0.0],
        [-0.35, 0.0, 0.0],
        [-0.35, -0.65, 0.0],
        [-0.35, 0.65, 0.0],
        [0.0, -0.65, 1.0],
        [0.0, 0.65, 1.0],
    ],
    dtype=np.float32,
)  # throttle, steering, brake
VISUAL_DIM, HISTORY_DIM, STATE_DIM, QUERY_DIM = 768, 90, 858, 867
N_ACTIONS, HISTORY_LENGTH = len(ACTIONS), 10


def action_id(value):
    if (
        not isinstance(value, (int, np.integer))
        or isinstance(value, bool)
        or not 0 <= value < N_ACTIONS
    ):
        raise ValueError("Action must be an integer ID in [0, 8]")
    return int(value)


class ActionHistory:
    def __init__(self):
        self.executed = deque(maxlen=HISTORY_LENGTH)

    def reset(self):
        self.executed.clear()

    def append_executed(self, action):
        self.executed.append(action_id(action))

    def encode(self):
        encoded = np.zeros((HISTORY_LENGTH, N_ACTIONS), np.float32)
        if self.executed:
            encoded[
                np.arange(HISTORY_LENGTH - len(self.executed), HISTORY_LENGTH),
                list(self.executed),
            ] = 1.0
        return encoded.ravel()

    def state(self, visual):
        visual = np.asarray(visual, np.float32)
        if visual.shape != (VISUAL_DIM,) or not np.isfinite(visual).all():
            raise ValueError(
                "Expected one finite 768-dimensional current-frame feature"
            )
        return np.concatenate([visual, self.encode()])


def action_queries(state):
    state = np.asarray(state, np.float32)
    if state.shape != (STATE_DIM,) or not np.isfinite(state).all():
        raise ValueError("Expected one finite 858-dimensional state")
    return np.concatenate(
        [
            np.repeat(state[None], N_ACTIONS, axis=0),
            np.eye(N_ACTIONS, dtype=np.float32),
        ],
        axis=1,
    )


def pool_dino_tokens(hidden, num_register_tokens=4):
    if (
        num_register_tokens != 4
        or hidden.ndim != 3
        or tuple(hidden.shape[1:]) != (201, 384)
    ):
        raise ValueError(
            "Expected ViT-S/16: 1 CLS, 4 registers, 196 patch tokens, width 384"
        )
    visual = torch.cat(
        [hidden[:, 0], hidden[:, 1 + num_register_tokens :].mean(dim=1)], dim=-1
    )
    if not torch.isfinite(visual).all():
        raise ValueError("Nonfinite DINO features")
    return visual.float()


class FrozenDino:
    def __init__(self, model_path, device="cuda"):
        from transformers import AutoModel

        self.device = torch.device(device)
        self.model = (
            AutoModel.from_pretrained(model_path, local_files_only=True)
            .to(self.device)
            .eval()
        )
        self.model.requires_grad_(False)
        c = self.model.config
        if (c.hidden_size, c.patch_size, c.image_size, c.num_register_tokens) != (
            384,
            16,
            224,
            4,
        ):
            raise ValueError("Unexpected DINO configuration")
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(
            1, 3, 1, 1
        )
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(
            1, 3, 1, 1
        )

    @torch.inference_mode()
    def encode(self, jpeg_frames):
        if not 1 <= len(jpeg_frames) <= 4:
            raise ValueError("Expected 1-4 current frames")
        arrays = []
        for raw in jpeg_frames:
            with Image.open(BytesIO(raw)) as im:
                if im.size != (1280, 720):
                    raise ValueError("Unexpected camera resolution")
                arrays.append(
                    np.array(
                        im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                    )
                )
        pixels = (
            torch.from_numpy(np.stack(arrays))
            .to(self.device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
            / 255.0
        )
        hidden = self.model(
            pixel_values=(pixels - self.mean) / self.std
        ).last_hidden_state
        return (
            pool_dino_tokens(hidden, self.model.config.num_register_tokens)
            .cpu()
            .numpy()
        )


def epsilon_online_episode(episode):
    if (
        not isinstance(episode, (int, np.integer))
        or isinstance(episode, bool)
        or episode < 0
    ):
        raise ValueError("Invalid global online episode ID")
    return max(0.01, 0.7 * (0.01 / 0.7) ** (int(episode) / 600))


def select_action_episode(predictions, rng, episode):
    values = np.asarray(predictions, np.float64)
    if values.shape != (N_ACTIONS,) or not np.isfinite(values).all():
        raise ValueError("Expected nine finite behavior-action predictions")
    if rng.random() < epsilon_online_episode(episode):
        return int(rng.integers(N_ACTIONS)), True
    return int(values.argmax()), False


def exploration_rng(lane, master_seed=0):
    if not 0 <= lane < 4:
        raise ValueError("Invalid lane")
    return np.random.default_rng(np.random.SeedSequence([master_seed, lane]))
