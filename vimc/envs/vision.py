from collections import OrderedDict
import io
import time
import hashlib
import numpy as np

from ..algorithms import VIMC_PRO


class DinoVision:
    def __init__(self, path, device="cuda", cache_size=0):
        from transformers import AutoImageProcessor, AutoModel

        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModel.from_pretrained(path, local_files_only=True).to(device).eval()
        )
        self.model.requires_grad_(False)

        self._cache = OrderedDict()
        self._cache_size = cache_size
        self.profile = dict(
            preprocess_seconds=0.0, encode_seconds=0.0, cache_hits=0, forwards=0
        )

    @classmethod
    def from_config(cls, cfg):
        size = cfg.get(
            "vision_cache_size",
            256 if cfg.get("algorithm") == VIMC_PRO else 0,
        )
        return cls(cfg["vision_path"], cfg["device"], cache_size=size)

    def encode(self, png):
        # Cache only the frozen image features. Each adapter appends its current clock afterwards.
        if not self._cache_size:
            return self._forward(png)
        if png in self._cache:
            self._cache.move_to_end(png)
            if hasattr(self, "profile"):
                self.profile["cache_hits"] += 1
        else:
            self._cache[png] = self._forward(png).copy()
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return self._cache[png].copy()

    def _forward(self, png):
        from PIL import Image

        with Image.open(io.BytesIO(png)) as image:
            return self._forward_image(image.convert("RGB"))

    def encode_image(self, image):
        key = hashlib.sha256(image.tobytes()).digest()
        if self._cache_size and key in self._cache:
            self._cache.move_to_end(key)
            self.profile["cache_hits"] += 1
            return self._cache[key].copy()
        value = self._forward_image(image)
        if self._cache_size:
            self._cache[key] = value.copy()
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return value

    def _forward_image(self, image):
        import torch

        started = time.monotonic()
        inputs = self.processor(images=[image], return_tensors="pt").to(self.device)
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        self.profile["preprocess_seconds"] += time.monotonic() - started
        started = time.monotonic()
        with torch.inference_mode():
            value = self.model(**inputs).last_hidden_state[0, 0].float().cpu().numpy()
        self.profile["encode_seconds"] += time.monotonic() - started
        self.profile["forwards"] += 1
        if value.shape != (384,) or not np.isfinite(value).all():
            raise ValueError("DINO must return 384 finite CLS features")
        return value
